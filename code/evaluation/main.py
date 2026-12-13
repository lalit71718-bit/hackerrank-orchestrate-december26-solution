"""Evaluator for the campaign-planning agent.

For every case it reviews the trace from evidence retrieval to the final plan:
  EVIDENCE  - required retrieval tools were called; cited sources exist and were published by the cutoff;
              the reports behind each funded cell (outcome, secondary, limit, scope) are cited.
  REASONING - decision metrics recompute from the records; analyzed comparisons use real, visible tests and
              report both arms; proposed tests carry a decision rule (and cost/feasibility fields when the
              request prices a test); timestamp / creative asks are answered.
  DECISION  - only eligible scopes and fundable cells; scope caps, ad limits and budget respected; the
              secondary limit holds for every funded cell; unallocated budget reconciles; agreement with
              the verified reference allocation.
Optionally an LLM judge (--judge) scores evidence / reasoning / decision 1-5 for a qualitative verdict.
With --gold (sample_output.csv) it also scores agreement with the worked plans.

Writes evaluation/evaluation.md (one verdict per case) and evaluation/results.json.
  python code/evaluation/main.py --output output.csv --traces code/traces
  python code/evaluation/main.py --requests dataset/sample_marketing_requests.csv --output code/runs/sample/output.csv \
         --traces code/runs/sample/traces --gold dataset/sample_output.csv --md code/runs/sample/evaluation.md --judge
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from agent.data import REPO_ROOT, DataStore, get_store  # noqa: E402
from agent.metrics import CaseEvidence  # noqa: E402
from agent.validate import check_allocations, norm_allocs, same_allocation  # noqa: E402

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
REQUIRED_TOOLS = {"get_campaign_brief", "list_scopes", "query_performance"}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def asks(question: str) -> dict:
    q = question.lower()
    return {
        "test": bool(re.search(r"\btest\b|experiment|a/b|comparison|arm\b|arms\b", q)),
        "priced_test": bool(re.search(r"per arm|each arm|per-arm|\bfee\b|fees", q)),
        "timestamp": "timestamp" in q or "opening" in q or "second" in q and "video" in q,
        "creative": bool(re.search(r"creative|copy|headline|image|video|opening|still|sentence|line\b|message|brief", q)),
        "peer": bool(re.search(r"peer|competitor|meesho|dunkin|benchmark", q)),
    }


def eval_case(store, req, row: dict | None, trace: dict | None, gold: dict | None) -> dict:
    rules = (trace or {}).get("request_rules") or None
    ev = CaseEvidence(store, req, rules)
    res = {"case_id": req["case_id"], "checks": {}, "issues": [], "metrics": {"request_rules": ev.rules}}
    C, I = res["checks"], res["issues"]

    # ---------------------------------------------------------------- schema
    if row is None:
        C["schema"] = False
        I.append("no output row")
        res["verdict"] = "fail"
        return res
    parsed = {}
    schema_ok = True
    for k in COLUMNS[1:]:
        if k.endswith("_json"):
            try:
                v = json.loads(row[k]) if isinstance(row[k], str) else row[k]
                if not isinstance(v, list):
                    raise ValueError("not an array")
                parsed[k] = v
            except Exception as e:
                schema_ok = False
                parsed[k] = []
                I.append(f"{k} invalid: {e}")
    C["schema"] = schema_ok

    # ---------------------------------------------------------------- decision
    allocs = norm_allocs(parsed["allocations_json"])
    probs = check_allocations(ev, allocs)
    C["allocations_valid"] = not probs
    I.extend(probs)
    total = sum(float(a["allocation_usd"]) for a in allocs)
    un = _f(row["unallocated_budget_usd"])
    C["budget_reconciles"] = un is not None and abs(un - (ev.budget - total)) < 0.011 and total <= ev.budget + 1e-6
    if not C["budget_reconciles"]:
        I.append(f"unallocated {un} != budget {ev.budget} - allocated {round(total, 2)}")
    ref = ev.reference_allocation()
    C["matches_reference"] = same_allocation(allocs, ref["allocations"])
    if not C["matches_reference"]:
        I.append("allocation differs from the verified reference allocation")
    funded_cells = [ev.cells.get((a["ad_variant_id"], a["scope"]["scope_id"])) for a in allocs]
    C["secondary_limit_respected"] = all(c is not None and ev.secondary(c)["meets_limit"] for c in funded_cells)

    # ---------------------------------------------------------------- evidence
    tools_called = {c["tool"] for c in (trace or {}).get("tool_calls", [])}
    C["required_retrieval"] = REQUIRED_TOOLS <= tools_called
    if not C["required_retrieval"]:
        I.append(f"missing retrieval: {sorted(REQUIRED_TOOLS - tools_called)}")
    cited = {r.get("source_id") for r in parsed["evidence_refs_json"] if isinstance(r, dict)}
    need = set()
    for a, c in zip(allocs, funded_cells):
        if c is None:
            continue
        need.update(c.outcome_refs)
        need.update(c.sec_refs)
        lim = ev.limits.get((a["ad_variant_id"], a["scope"]["scope_id"]))
        if lim:
            need.add(lim["limit_id"])
    cov = (len(need & cited) / len(need)) if need else 1.0
    res["metrics"]["funded_evidence_citation_coverage"] = round(cov, 2)
    C["funded_evidence_cited"] = cov >= 0.5
    if cov < 1.0:
        I.append(f"uncited evidence for funded cells: {sorted(need - cited)[:6]}")
    # cited ids published by the cutoff
    late = []
    for tbl, key in (("outcome_reports", "report_id"), ("secondary_reports", "report_id"),
                     ("ad_limits", "limit_id"), ("video_segment_metrics", "segment_report_id")):
        for r in store.tables[tbl]:
            if r[key] in cited and r["reported_on"] > ev.as_of:
                late.append(r[key])
    C["no_post_cutoff_citations"] = not late
    if late:
        I.append(f"cites records published after the cutoff: {late}")

    # ---------------------------------------------------------------- reasoning
    dm_ok = True
    for d in parsed["decision_metrics_json"]:
        try:
            cell = ev.cells.get((d["ad_variant_id"], d["scope"]["scope_id"]))
        except Exception:
            dm_ok = False
            continue
        if cell is None:
            continue
        p, s = ev.primary(cell), ev.secondary(cell)
        pv, sv = d.get("primary", {}).get("value"), d.get("secondary", {}).get("value")
        if (pv is None) != (p["value"] is None) or (pv is not None and abs(float(pv) - float(p["value"])) > 0.02):
            dm_ok = False
        if (sv is None) != (s["value"] is None) or (sv is not None and abs(float(sv) - float(s["value"])) > 0.02):
            dm_ok = False
        if d.get("secondary", {}).get("meets_limit") != s["meets_limit"]:
            dm_ok = False
    C["decision_metrics_recompute"] = dm_ok and bool(parsed["decision_metrics_json"] or not ev.cells)
    a = asks(req["question"])
    comps = parsed["comparisons_json"]
    analyzed = [c for c in comps if c.get("status") == "analyzed"]
    proposed = [c for c in comps if c.get("status") == "proposed"]
    visible_tests = set()
    for d in ev.deliveries:
        for t in store.ab_by_delivery.get(d["delivery_id"], []):
            if all(r["reported_on"] <= ev.as_of for r in store.ab_by_comparison[t["comparison_id"]]):
                visible_tests.add(t["comparison_id"])
    C["analyzed_tests_valid"] = all(c.get("comparison_id") in visible_tests and c.get("finding") for c in analyzed)
    if visible_tests and a["test"]:
        C["uses_completed_test"] = bool({c.get("comparison_id") for c in analyzed} & visible_tests)
        if not C["uses_completed_test"]:
            I.append(f"completed test(s) {sorted(visible_tests)} not analyzed")
    C["proposed_tests_have_rule"] = all(c.get("decision_rule") and c.get("varied") and c.get("held_fixed") for c in proposed)
    if a["priced_test"]:
        C["test_cost_estimated"] = any("estimated_cost_usd" in c and "available_for_test_usd" in c and "fits_budget" in c for c in proposed)
        if not C["test_cost_estimated"]:
            I.append("priced test without estimated_cost_usd / available_for_test_usd / fits_budget")
        else:
            rollout = total
            for c in proposed:
                if "available_for_test_usd" in c and _f(c["available_for_test_usd"]) is not None:
                    if abs(_f(c["available_for_test_usd"]) - (ev.budget - rollout)) > 0.011:
                        I.append("available_for_test_usd does not equal budget minus rollout allocations")
                        C["test_cost_estimated"] = False
    ql = req["question"].lower()
    if "timestamp" in ql:
        recs = parsed["creative_recommendations_json"]
        has_ts = any(re.search(r"\d{1,2}:\d{2}", json.dumps(c)) for c in recs + comps)
        if "image detail" in ql or "line of copy" in ql:
            # "cite the specific timestamp, image detail, or line of copy": any concrete reference qualifies
            C["creative_reference_cited"] = has_ts or any(str(c.get("reference") or "").strip() for c in recs)
            if not C["creative_reference_cited"]:
                I.append("question asks for a timestamp / image detail / copy line but none is cited")
        else:
            C["timestamp_cited"] = has_ts
            if not has_ts:
                I.append("question asks for a timestamp but none is cited")
    # creative requirement in a signed limit/handoff: the funded creatives must have been inspected
    req_kw = ("cleared for", "not approved", "Match the visible", "approved package", "handoff")
    if any(any(k in l["reason"] for k in req_kw) for l in ev.limits.values()):
        inspected = {c["args"].get("ad_id") for c in (trace or {}).get("tool_calls", []) if c["tool"] == "inspect_creative"}
        C["funded_creative_inspected"] = all(a["ad_variant_id"] in inspected for a in allocs)
        if not C["funded_creative_inspected"]:
            I.append("a signed creative requirement applies but a funded ad's creative was not inspected")
    C["rationale_present"] = len(row.get("rationale", "").split()) >= 8

    # ---------------------------------------------------------------- gold agreement (samples only)
    if gold:
        g_alloc = norm_allocs(json.loads(gold["allocations_json"]))
        res["metrics"]["gold_allocation_match"] = same_allocation(allocs, g_alloc)
        res["metrics"]["gold_unallocated_match"] = abs((un or 0) - float(gold["unallocated_budget_usd"])) < 0.011
        g_refs = {r["source_id"] for r in json.loads(gold["evidence_refs_json"])}
        res["metrics"]["gold_evidence_recall"] = round(len(g_refs & cited) / len(g_refs), 2) if g_refs else 1.0
        g_comp = json.loads(gold["comparisons_json"])
        res["metrics"]["gold_comparison_types_match"] = sorted(c.get("status") for c in g_comp) == sorted(c.get("status") for c in comps)
        res["metrics"]["gold_creative_present_match"] = bool(json.loads(gold["creative_recommendations_json"])) == bool(parsed["creative_recommendations_json"])

    # ---------------------------------------------------------------- trace facts
    if trace:
        res["metrics"]["model_turns"] = len(trace.get("turns", []))
        res["metrics"]["used_fallback"] = bool(trace.get("used_fallback"))
        res["metrics"]["repair_round"] = bool(trace.get("repair"))
        res["metrics"]["allocation_override"] = bool(trace.get("allocation_override"))
        res["metrics"]["tools_called"] = sorted(tools_called)

    hard = ["schema", "allocations_valid", "budget_reconciles", "secondary_limit_respected"]
    if not all(C.get(k, True) for k in hard):
        res["verdict"] = "fail"
    elif all(v for v in C.values()):
        res["verdict"] = "pass"
    else:
        res["verdict"] = "minor_issues"
    return res


def judge_case(llm, req, row, trace, det) -> dict:
    from agent.planner import parse_json_obj
    from agent.prompts import JUDGE_SYSTEM
    calls = [{"tool": c["tool"], "args": c["args"], "caller": c["caller"], "ids": c["returned_ids"][:25]} for c in (trace or {}).get("tool_calls", [])]
    ev = get_store()
    cev = CaseEvidence(ev, req)
    facts = {"cells": [{k: c[k] for k in ("ad_id", "scope_id", "spend_usd", "qualifying_outcomes", "fundable", "fundable_reason")} |
                       {"primary": c["primary"].get("value"), "secondary": c["secondary"].get("value")} for c in cev.cell_table()],
             "scopes": [{k: s[k] for k in ("scope_id", "region", "audience", "eligible", "max_spend_usd")} for s in cev.scopes]}
    msg = (f"REQUEST\n{json.dumps({k: req[k] for k in ('case_id', 'question', 'as_of', 'budget_usd', 'objective', 'success_event', 'secondary_metric', 'secondary_operator', 'secondary_limit_pct')})}\n\n"
           f"KEY FACTS AT CUTOFF\n{json.dumps(facts)}\n\nTOOL CALLS\n{json.dumps(calls)}\n\n"
           f"DETERMINISTIC CHECKS\n{json.dumps({'checks': det['checks'], 'issues': det['issues']})}\n\n"
           f"PLAN\n{json.dumps({k: row[k] for k in COLUMNS})}")
    resp = llm.chat(JUDGE_SYSTEM, [{"role": "user", "text": msg}], tools=None, max_tokens=2000, purpose="judge", case_id=req["case_id"])
    out = parse_json_obj(resp.text) or {}
    if not out:
        try:
            out = json.loads(re.search(r"\{.*\}", resp.text, re.S).group(0))
        except Exception:
            out = {"verdict": "unparsed", "summary": resp.text[:200]}
    return out


def main():
    sys.path.insert(0, str(HERE.parent))
    from main import load_env_file
    load_env_file()
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(REPO_ROOT / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--output", default=str(REPO_ROOT / "output.csv"))
    ap.add_argument("--traces", default=str(HERE.parent / "traces"))
    ap.add_argument("--gold", default=None)
    ap.add_argument("--md", default=str(HERE / "evaluation.md"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--judge", action="store_true", help="also run the LLM judge")
    ap.add_argument("--judge-limit", type=int, default=0, help="judge only the first N cases (0 = all)")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    store = get_store()
    reqs = DataStore.load_requests(args.requests)
    with open(args.output, encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        header_ok = rdr.fieldnames == COLUMNS
        rows = {r["case_id"]: r for r in rdr}
    gold = {}
    if args.gold:
        with open(args.gold, encoding="utf-8", newline="") as f:
            gold = {r["case_id"]: r for r in csv.DictReader(f)}
    tdir = Path(args.traces)
    results = []
    for req in reqs:
        tp = tdir / f"{req['case_id']}.json"
        trace = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        results.append(eval_case(store, req, rows.get(req["case_id"]), trace, gold.get(req["case_id"])))

    judged = {}
    if args.judge:
        from agent.llm import UsageMeter, make_llm
        meter = UsageMeter(path=str(tdir / "usage.jsonl"))
        llm = make_llm(meter, role="judge")
        todo = [(req, r) for req, r in zip(reqs, results) if rows.get(req["case_id"])]
        if args.judge_limit:
            todo = todo[: args.judge_limit]

        def j(item):
            req, det = item
            tp = tdir / f"{req['case_id']}.json"
            trace = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
            try:
                return req["case_id"], judge_case(llm, req, rows[req["case_id"]], trace, det)
            except Exception as e:
                return req["case_id"], {"verdict": "error", "summary": str(e)[:200]}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for cid, out in ex.map(j, todo):
                judged[cid] = out
        for r in results:
            if r["case_id"] in judged:
                r["judge"] = judged[r["case_id"]]

    write_md(args, reqs, results, header_ok, len(rows))
    jpath = Path(args.json) if args.json else Path(args.md).with_name("results.json")
    jpath.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"wrote {args.md} and {jpath}")


def write_md(args, reqs, results, header_ok, nrows):
    n = len(results)
    cnt = lambda v: sum(1 for r in results if r["verdict"] == v)
    rate = lambda k: (sum(1 for r in results if r["checks"].get(k)) / max(1, sum(1 for r in results if k in r["checks"])))
    lines = ["# Evaluation report", "",
             f"Requests: `{Path(args.requests).name}` ({n}) · output: `{Path(args.output).name}` ({nrows} rows, header {'OK' if header_ok else 'MISMATCH'}) · traces: `{Path(args.traces).name}`", "",
             "Each case is checked from evidence retrieval to decision by deterministic checks (recomputed from the SQLite records at the request's `as_of`)"
             + (" plus an LLM judge" if any("judge" in r for r in results) else "") + ".", "",
             "## Summary", "",
             f"- Verdicts: **pass {cnt('pass')}**, minor_issues {cnt('minor_issues')}, fail {cnt('fail')}", ""]
    keys = ["schema", "allocations_valid", "budget_reconciles", "secondary_limit_respected", "matches_reference",
            "required_retrieval", "funded_evidence_cited", "no_post_cutoff_citations", "decision_metrics_recompute",
            "analyzed_tests_valid", "uses_completed_test", "proposed_tests_have_rule", "test_cost_estimated",
            "timestamp_cited", "creative_reference_cited", "funded_creative_inspected", "rationale_present"]
    lines += ["| Check | Group | Pass rate | Cases checked |", "|---|---|---|---|"]
    group = {"schema": "decision", "allocations_valid": "decision", "budget_reconciles": "decision",
             "secondary_limit_respected": "decision", "matches_reference": "decision", "required_retrieval": "evidence",
             "funded_evidence_cited": "evidence", "no_post_cutoff_citations": "evidence"}
    for k in keys:
        m = sum(1 for r in results if k in r["checks"])
        if m:
            lines.append(f"| {k} | {group.get(k, 'reasoning')} | {rate(k):.1%} | {m} |")
    met = [r["metrics"] for r in results]
    if any("gold_allocation_match" in m for m in met):
        g = [m for m in met if "gold_allocation_match" in m]
        avg = lambda k: sum(float(m[k]) for m in g) / len(g)
        lines += ["", "### Agreement with worked sample plans", "",
                  f"- allocation exact match: {avg('gold_allocation_match'):.1%}",
                  f"- unallocated budget match: {avg('gold_unallocated_match'):.1%}",
                  f"- evidence recall of gold source_ids: {avg('gold_evidence_recall'):.1%}",
                  f"- comparison types (analyzed/proposed) match: {avg('gold_comparison_types_match'):.1%}",
                  f"- creative recommendation presence match: {avg('gold_creative_present_match'):.1%}"]
    if any("model_turns" in m for m in met):
        t = [m for m in met if "model_turns" in m]
        lines += ["", "### Agent behaviour", "",
                  f"- mean model turns per case: {sum(m['model_turns'] for m in t) / len(t):.2f}",
                  f"- repair round triggered: {sum(m['repair_round'] for m in t)} cases",
                  f"- allocation overridden by verifier: {sum(m['allocation_override'] for m in t)} cases",
                  f"- deterministic fallback (no model plan): {sum(m['used_fallback'] for m in t)} cases"]
    js = [r["judge"] for r in results if "judge" in r and isinstance(r["judge"], dict) and r["judge"].get("evidence")]
    if js:
        av = lambda k: sum(float(j.get(k, 0) or 0) for j in js) / len(js)
        lines += ["", "### LLM judge", "", f"- judged cases: {len(js)}",
                  f"- mean scores (1-5): evidence {av('evidence'):.2f}, reasoning {av('reasoning'):.2f}, decision {av('decision'):.2f}",
                  f"- judge verdicts: pass {sum(1 for j in js if j.get('verdict') == 'pass')}, minor_issues {sum(1 for j in js if j.get('verdict') == 'minor_issues')}, fail {sum(1 for j in js if j.get('verdict') == 'fail')}"]
    lines += ["", "## Per-case verdicts", "",
              "| case_id | verdict | judge | failed checks / issues |", "|---|---|---|---|"]
    for r in results:
        failed = [k for k, v in r["checks"].items() if not v]
        j = r.get("judge") or {}
        jtxt = f"{j.get('verdict', '')} E{j.get('evidence', '-')}/R{j.get('reasoning', '-')}/D{j.get('decision', '-')}" if j else ""
        note = "; ".join(failed) if failed else "all checks passed"
        if j.get("summary"):
            note += " — judge: " + str(j["summary"]).replace("|", "/")[:160]
        lines.append(f"| {r['case_id']} | {r['verdict']} | {jtxt} | {note} |")
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
