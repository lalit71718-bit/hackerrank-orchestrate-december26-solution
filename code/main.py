"""Run the campaign-planning agent over a requests CSV and write output.csv.

Examples (from the repository root):
  python code/main.py                                   # all 500 scored requests -> output.csv
  python code/main.py --requests dataset/sample_marketing_requests.csv --out code/runs/sample_output.csv --traces code/runs/sample_traces
  python code/main.py --limit 5 --workers 1             # quick smoke test
  python code/main.py --no-llm                          # deterministic fallback only (no API key needed)

The run is resumable: a case whose trace already exists in --traces is not re-run (use --force).
Provider/model come from env: LLM_PROVIDER = gemini | organizer | anthropic, LLM_MODEL, LLM_RPM.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.data import DataStore, REPO_ROOT, get_store  # noqa: E402
from agent.llm import UsageMeter, make_llm  # noqa: E402
from agent.planner import CreativeDescriber, PlannerAgent  # noqa: E402

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def load_env_file():
    """Load code/.env (KEY=VALUE lines) if present, without overriding real environment variables."""
    p = Path(__file__).resolve().parent / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def dumps(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def write_output(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r["case_id"], dumps(r["allocations_json"]), r["unallocated_budget_usd"],
                        dumps(r["decision_metrics_json"]), dumps(r["creative_recommendations_json"]),
                        dumps(r["comparisons_json"]), dumps(r["evidence_refs_json"]), r["rationale"]])


def main():
    load_env_file()
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(REPO_ROOT / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--out", default=str(REPO_ROOT / "output.csv"))
    ap.add_argument("--traces", default=str(Path(__file__).resolve().parent / "traces"))
    ap.add_argument("--usage", default=None, help="usage jsonl (default: <traces>/usage.jsonl)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("AGENT_WORKERS", "2")))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cases", default="", help="comma-separated case_ids to run")
    ap.add_argument("--force", action="store_true", help="re-run cases that already have a trace")
    ap.add_argument("--no-llm", action="store_true", help="deterministic fallback only")
    ap.add_argument("--priority", action="store_true", help="run the hardest requests first")
    ap.add_argument("--skip-failed", action="store_true", help="do not save a case whose model call failed (leave it for another run)")
    ap.add_argument("--easy-first", action="store_true", help="run the simplest requests first (for a second, weaker model)")
    ap.add_argument("--stop-on-quota", action="store_true", help="stop (leave cases unsolved) when every model's daily quota is exhausted")
    args = ap.parse_args()

    store = get_store()
    reqs = DataStore.load_requests(args.requests)
    if args.cases:
        want = set(args.cases.split(","))
        reqs = [r for r in reqs if r["case_id"] in want]
    if args.limit:
        reqs = reqs[: args.limit]
    tdir = Path(args.traces)
    tdir.mkdir(parents=True, exist_ok=True)
    meter = UsageMeter(path=args.usage or str(tdir / "usage.jsonl"))

    llm = None if args.no_llm else make_llm(meter)
    vision_llm = llm
    if llm and os.environ.get("VISION_PROVIDER"):
        vision_llm = make_llm(meter, role="vision")
    describer = CreativeDescriber(store, vision_llm) if llm else None
    agent = PlannerAgent(store, llm, describer)
    print(f"provider={getattr(llm, 'provider', 'none')} model={getattr(llm, 'model', '-')} "
          f"vision={getattr(vision_llm, 'provider', '-') if llm else '-'}/{getattr(vision_llm, 'model', '-') if llm else '-'} "
          f"cases={len(reqs)} workers={args.workers}", flush=True)

    def priority(r):
        """Hardest requests first: tests, timestamps, creatives, peers and text-only rules need the model most."""
        q = r["question"].lower()
        score = sum(k in q for k in ("test", "a/b", "timestamp", "opening", "creative", "copy", "peer", "image",
                                     "video", "sentence", "per arm", "at least", "signed", "contribution", "brief"))
        return (-score, r["case_id"])

    todo = [r for r in reqs if args.force or not (tdir / f"{r['case_id']}.json").exists()]
    if args.priority or args.easy_first:
        todo.sort(key=priority, reverse=args.easy_first)
    print(f"{len(reqs) - len(todo)} cases already done, {len(todo)} to run", flush=True)
    stop = threading.Event()

    def claim(cid) -> bool:
        """Several processes (e.g. Gemini and Groq) can share one traces dir: a lock file claims a case."""
        lock = tdir / f"{cid}.lock"
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            # stale lock (older than 30 min) can be taken over
            if time.time() - lock.stat().st_mtime > 1800:
                lock.unlink(missing_ok=True)
                return claim(cid)
            return False

    def work(r):
        cid = r["case_id"]
        if stop.is_set() or (not args.force and (tdir / f"{cid}.json").exists()) or not claim(cid):
            return cid, None
        try:
            row, trace = agent.run(r)
            if args.stop_on_quota and "daily quota exhausted" in str(trace.get("error", "")):
                stop.set()  # keep the case unsolved so a later run (after the quota reset) can do it properly
                return cid, {"quota_stop": trace["error"]}
            if args.skip_failed and trace.get("used_fallback"):
                return cid, {"skipped": trace.get("error", "")[:200]}
            (tdir / f"{cid}.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            return cid, trace
        finally:
            (tdir / f"{cid}.lock").unlink(missing_ok=True)

    t0 = time.time()
    done = 0
    fatal = None
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(work, r): r["case_id"] for r in todo}
        for f in as_completed(futs):
            cid = futs[f]
            try:
                _, trace = f.result()
                if trace is None:
                    continue
                if "skipped" in trace:
                    print(f"skip {cid}: {trace['skipped'][:120]}", flush=True)
                    continue
                if "quota_stop" in trace:
                    fatal = trace["quota_stop"]
                    continue
                done += 1
                flag = "fallback" if trace.get("used_fallback") else ("override" if trace.get("allocation_override") else "ok")
                print(f"[{done}/{len(todo)}] {cid} {flag} {trace.get('seconds')}s model={trace.get('model_used') or trace.get('model')}", flush=True)
                if "daily quota exhausted" in str(trace.get("error", "")):
                    fatal = trace["error"]
            except Exception as e:  # pragma: no cover
                print(f"{cid} crashed: {e}", flush=True)
    print(f"finished in {round(time.time() - t0)}s, {done} cases written", flush=True)
    if fatal:
        print("STOPPED: daily quota exhausted on every configured model. Re-run the same command after the quota resets; "
              "finished cases are kept.", flush=True)

    rows = []
    missing = []
    for r in reqs:
        p = tdir / f"{r['case_id']}.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8"))["final"])
        else:
            missing.append(r["case_id"])
    write_output(rows, Path(args.out))
    print(f"wrote {len(rows)} rows to {args.out}" + (f" ({len(missing)} missing)" if missing else ""), flush=True)


if __name__ == "__main__":
    main()
