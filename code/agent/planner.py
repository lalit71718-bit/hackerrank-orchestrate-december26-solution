"""The planning agent: tool-use loop -> JSON plan -> deterministic verification -> (one repair round) -> output row.

Flow per request
  1. prefetch: the core retrieval tools (brief, scopes, performance, reference allocation, A/B tests,
     video segments) are executed and logged, and their results are given to the model up front.
     This saves 1-2 model round trips per case (important on free tiers) without hiding any tool.
  2. tool loop: the model may call any tool (inspect_creative, get_peer_ads, plan_test_feasibility,
     calculate, or re-query) until it answers with the JSON plan (max MAX_TURNS model calls).
  3. verification: allocations are checked against eligibility, caps, ad limits, budget, cutoff status
     and the secondary limit, and compared with the deterministic reference allocation. On a problem
     the model gets one repair round with the verifier's findings.
  4. fallback: if the plan is still invalid (or the model is unavailable) the verified reference
     allocation is used and the trace records why.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from .data import DataStore
from .llm import BaseLLM
from .media import image_frames, video_frames
from .metrics import CaseEvidence
from .prompts import DESCRIBE_PROMPT, PREFETCH_INTRO, REPAIR_PROMPT, SYSTEM_PROMPT
from .tools import TOOL_SPECS, ToolBox
from .validate import finalize

CODE_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = CODE_DIR / "cache"
MAX_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "6"))


# ---------------------------------------------------------------------------- creative describer (cached)
class CreativeDescriber:
    """Describes each media file once with the vision model and caches the text on disk."""

    def __init__(self, store: DataStore, llm: BaseLLM | None):
        self.store = store
        self.llm = llm
        self.path = CACHE_DIR / "creative_descriptions.json"
        self.lock = threading.Lock()
        self.media_locks: dict[str, threading.Lock] = {}
        CACHE_DIR.mkdir(exist_ok=True)
        self.cache = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def _segment_boundaries(self, ad_id: str) -> list[int]:
        out = set()
        for d in self.store.deliveries_by_ad.get(ad_id, []):
            for s in self.store.segments_by_delivery.get(d["delivery_id"], []):
                out.update([s["segment_start_ms"], s["segment_end_ms"]])
        return sorted(out)

    def __call__(self, ad_id: str, case_id: str | None = None) -> str:
        ad = self.store.ad_by_id[ad_id]
        mp = ad["media_path"]
        with self.lock:
            if mp in self.cache:
                return self.cache[mp]
            lk = self.media_locks.setdefault(mp, threading.Lock())
        with lk:
            if mp in self.cache:
                return self.cache[mp]
            if self.llm is None:
                return "vision model not configured"
            p = self.store.media_abspath(mp)
            is_video = p.suffix.lower() in (".mp4", ".mov", ".webm")
            frames = video_frames(p, max_frames=10, extra_ms=self._segment_boundaries(ad_id)) if is_video else image_frames(p)
            if not frames:
                return "media could not be decoded"
            prompt = DESCRIBE_PROMPT.format(brand=ad["brand"], copy=ad["ad_copy"], cta=ad["cta"],
                                            kind="video frames" if is_video else "image")
            resp = self.llm.chat("You describe ad creatives precisely.", [{"role": "user", "text": prompt, "images": frames}],
                                 max_tokens=1200, purpose="vision", case_id=case_id)
            desc = resp.text.strip() or "no description returned"
            with self.lock:
                self.cache[mp] = desc
                self.path.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False), encoding="utf-8")
            return desc


# ---------------------------------------------------------------------------- helpers
def parse_json_obj(text: str) -> dict | None:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(t[start:i + 1])
                        if isinstance(v, dict) and ("allocations" in v or "rationale" in v):
                            return v
                    except json.JSONDecodeError:
                        pass
                    break
        start = t.find("{", start + 1)
    return None


def request_view(req: dict) -> dict:
    return {k: req[k] for k in ("case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd",
                                "objective", "success_event", "outcome_value_usd", "incentive_cost_usd",
                                "secondary_metric", "secondary_operator", "secondary_limit_pct")}


def prefetch(tb: ToolBox) -> list[tuple[str, dict, str]]:
    calls = [("get_campaign_brief", {"campaign_id": tb.req["campaign_id"]}), ("list_scopes", {}),
             ("query_performance", {}), ("get_reference_allocation", {})]
    dids = {d["delivery_id"] for d in tb.ev.deliveries}
    if any(tb.store.ab_by_delivery.get(d) for d in dids):
        calls.append(("get_ab_tests", {}))
    if any(tb.store.segments_by_delivery.get(d) for d in dids):
        calls.append(("get_video_segments", {}))
    if os.environ.get("PREFETCH_CREATIVES") == "1":
        # campaign ads delivered in eligible scopes; descriptions come from the on-disk cache (no model call when cached)
        ads = sorted({d["ad_id"] for d in tb.ev.deliveries
                      if tb.store.scope_by_id[d["scope_id"]].get("eligible") and tb.store.ad_by_id[d["ad_id"]]["ad_source"] == "campaign"})
        calls += [("inspect_creative", {"ad_id": a}) for a in ads]
    return [(n, a, tb.call(n, a, caller="prefetch")) for n, a in calls]


def fallback_plan(ev: CaseEvidence, reason: str) -> dict:
    """Deterministic plan used when no model is available or the model's plan could not be repaired."""
    ref = ev.reference_allocation()
    allocs = ref["allocations"]
    cells = ev.cell_table()
    dm = [{"ad_variant_id": c["ad_id"], "scope": {"scope_id": c["scope_id"]}, "note": c["fundable_reason"]}
          for c in cells if ev.store.scope_by_id[c["scope_id"]].get("eligible")]
    refs = []
    for a in allocs:
        c = ev.cells[(a["ad_variant_id"], a["scope"]["scope_id"])]
        refs.append({"source_id": a["scope"]["scope_id"], "detail": f"eligible scope, cap ${ev.store.scope_by_id[a['scope']['scope_id']]['max_spend_usd']}"})
        for r in c.outcome_refs:
            refs.append({"source_id": r, "detail": f"{a['ad_variant_id']} qualifying outcomes ({c.outcomes})"})
        for r in c.sec_refs:
            refs.append({"source_id": r, "detail": f"{a['ad_variant_id']} {ev.sec_metric} {c.sec_num}/{c.sec_den}"})
        lim = ev.limits.get((a["ad_variant_id"], a["scope"]["scope_id"]))
        if lim:
            refs.append({"source_id": lim["limit_id"], "detail": lim["reason"]})
    parts = []
    for a in allocs:
        c = ev.cells[(a["ad_variant_id"], a["scope"]["scope_id"])]
        p, s = ev.primary(c), ev.secondary(c)
        parts.append(f"Fund {a['ad_variant_id']} in {a['scope']['scope_id']} with ${a['allocation_usd']} ({p['name']} {p['value']}, {s['name']} {s['value']}% vs {ev.op} {ev.limit}%).")
    rat = " ".join(parts) or "No placement has confirmed outcomes and a confirmed secondary metric within the limit at the cutoff, so the budget is held."
    rat += f" ${ref['unallocated_budget_usd']} stays unallocated because the remaining eligible placements are capped, pending or fail the secondary limit."
    return {"allocations": allocs, "decision_metrics": dm, "creative_recommendations": [], "comparisons": [],
            "evidence_refs": refs, "rationale": rat, "_fallback_reason": reason}


# ---------------------------------------------------------------------------- the agent
class PlannerAgent:
    def __init__(self, store: DataStore, llm: BaseLLM | None, describer: CreativeDescriber | None = None):
        self.store = store
        self.llm = llm
        self.describer = describer

    def run(self, req: dict) -> tuple[dict, dict]:
        """Returns (output row fields, trace)."""
        t0 = time.time()
        desc = (lambda ad_id: self.describer(ad_id, req["case_id"])) if self.describer else None
        tb = ToolBox(self.store, req, describer=desc)
        ev = tb.ev
        trace = {"case_id": req["case_id"], "request": request_view(req),
                 "provider": getattr(self.llm, "provider", None), "model": getattr(self.llm, "model", None),
                 "turns": [], "repair": None}
        pre = prefetch(tb)
        plan, err = None, None
        history: list[dict] = []
        if self.llm is not None:
            try:
                plan = self._loop(req, tb, pre, trace, history)
            except Exception as e:  # keep the batch running; record the failure
                err = f"{type(e).__name__}: {e}"
                trace["error"] = err
        if plan is None:
            plan = fallback_plan(ev, err or ("no model configured" if self.llm is None else "model returned no parsable plan"))
            trace["used_fallback"] = plan["_fallback_reason"]
        row, report = finalize(ev, plan, tb.retrieved_ids)

        # one repair round when the verifier disagrees
        # comparison-format problems are fixed deterministically; only money problems cost a repair call
        if self.llm is not None and "_fallback_reason" not in plan and (report["allocation_problems"] or (not report["matches_reference"] and not plan.get("deviation_reason"))):
            problems = report["allocation_problems"] + report["comparison_problems"]
            if not report["matches_reference"] and not report["allocation_problems"]:
                problems.append("Your allocation differs from the verified reference allocation (check ranking order, caps and remaining budget).")
            trace["repair"] = {"problems": problems, "first_allocations": row["allocations_json"]}
            try:
                ev_r = CaseEvidence(self.store, req, plan.get("request_rules")) if plan.get("request_rules") else ev
                plan2 = self._repair(req, history, trace, problems, ev_r.reference_allocation())
            except Exception as e:
                plan2 = None
                trace["repair"]["error"] = f"{type(e).__name__}: {e}"
            if plan2 is not None:
                row2, report2 = finalize(ev, plan2, tb.retrieved_ids)
                trace["repair"]["second_allocations"] = row2["allocations_json"]
                plan, row, report = plan2, row2, report2
        # a priced test without cost fields: ask once for the test terms (the verifier then computes cost / fit)
        q = req["question"].lower()
        priced = any(k in q for k in ("per arm", "each arm", "per-arm", "setup fee", "one-time"))
        props = [c for c in row["comparisons_json"] if c.get("status") == "proposed"]
        if self.llm is not None and "_fallback_reason" not in plan and priced and (not props or any("estimated_cost_usd" not in c for c in props)):
            trace["test_terms_repair"] = True
            try:
                plan3 = self._repair(req, history, trace, [
                    "The request prices a test. Include a proposed comparison and put the test terms in request_rules: "
                    "test_cost_per_arm_usd, test_arms, test_fees_usd and, if a result date is given, test_result_needed_by, "
                    "test_delivery_days, test_reporting_days. Keep the allocations unchanged unless they were wrong."],
                    CaseEvidence(self.store, req, plan.get("request_rules")).reference_allocation())
            except Exception as e:
                plan3 = None
                trace["test_terms_repair_error"] = f"{type(e).__name__}: {e}"
            if plan3 is not None:
                merged = dict(plan3)
                if not merged.get("allocations"):
                    merged["allocations"] = plan.get("allocations")
                row3, report3 = finalize(ev, merged, tb.retrieved_ids)
                if not report3["allocation_problems"]:
                    plan, row, report = merged, row3, report3
        policy = os.environ.get("ALLOCATION_POLICY", "verified")
        soft_ok = policy == "trust_valid" or (policy == "verified" and plan.get("deviation_reason"))
        if report["allocation_problems"] or (not report["matches_reference"] and not soft_ok):
            # keep the model's narrative pieces but enforce the verified allocation (with the model's request rules)
            ev_r = CaseEvidence(self.store, req, plan.get("request_rules")) if plan.get("request_rules") else ev
            fb = fallback_plan(ev_r, "allocation failed verification after repair")
            trace["allocation_override"] = {"problems": report["allocation_problems"],
                                            "model_allocations": row["allocations_json"],
                                            "verified_allocations": fb["allocations"]}
            merged = dict(plan)
            merged["allocations"] = fb["allocations"]
            if report["allocation_problems"] or "_fallback_reason" in plan:
                merged["rationale"] = fb["rationale"] if "_fallback_reason" in plan else (plan.get("rationale", "") + " [Verifier note: allocations were corrected to the verified plan: " + fb["rationale"] + "]")
            row, report = finalize(ev, merged, tb.retrieved_ids)
        trace["tool_calls"] = tb.calls
        trace["retrieved_ids"] = sorted(tb.retrieved_ids)
        trace["verification"] = report
        trace["request_rules"] = report.get("request_rules")
        trace["deviation_reason"] = plan.get("deviation_reason")
        trace["final"] = row
        trace["seconds"] = round(time.time() - t0, 1)
        trace["model_used"] = getattr(self.llm, "model", None)
        return row, trace

    # ------------------------------------------------------------------ model loop
    def _loop(self, req, tb: ToolBox, pre, trace, history: list[dict]) -> dict | None:
        blocks = [f"REQUEST\n{json.dumps(request_view(req), ensure_ascii=False)}", PREFETCH_INTRO]
        for name, args, result in pre:
            blocks.append(f"TOOL {name}({json.dumps(args)}) ->\n{result}")
        history.append({"role": "user", "text": "\n\n".join(blocks)})
        for turn in range(MAX_TURNS):
            last = turn == MAX_TURNS - 1
            if last:
                history.append({"role": "user", "text": "Tool budget reached. Reply now with ONLY the final JSON plan."})
            resp = self.llm.chat(SYSTEM_PROMPT, history, tools=TOOL_SPECS, purpose="agent",
                                 case_id=req["case_id"], max_tokens=int(os.environ.get("AGENT_MAX_TOKENS", "8000")))
            trace["turns"].append({"turn": turn, "text": resp.text[:20000], "tool_calls": resp.tool_calls,
                                   "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens,
                                   "stop_reason": resp.stop_reason})
            history.append({"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls, "raw": resp.raw})
            if resp.tool_calls:
                results = [{"id": tc["id"], "name": tc["name"], "content": tb.call(tc["name"], tc["args"])} for tc in resp.tool_calls]
                history.append({"role": "tool", "results": results})
                continue
            plan = parse_json_obj(resp.text)
            if plan is not None:
                return plan
            history.append({"role": "user", "text": "Your reply was not a valid JSON object. Reply with ONLY the JSON plan."})
        return None

    def _repair(self, req, history, trace, problems, reference) -> dict | None:
        history.append({"role": "user", "text": REPAIR_PROMPT.format(problems="\n".join(f"- {p}" for p in problems),
                                                                    reference=json.dumps(reference))})
        resp = self.llm.chat(SYSTEM_PROMPT, history, tools=TOOL_SPECS, purpose="repair", case_id=req["case_id"],
                             max_tokens=int(os.environ.get("AGENT_MAX_TOKENS", "8000")))
        trace["turns"].append({"turn": "repair", "text": resp.text[:20000], "input_tokens": resp.input_tokens,
                               "output_tokens": resp.output_tokens})
        history.append({"role": "assistant", "text": resp.text, "tool_calls": [], "raw": resp.raw})
        return parse_json_obj(resp.text)
