"""Tools the agent can call. Every tool is read-only and respects the request's ``as_of`` cutoff.

Each tool returns plain JSON-serialisable data. ``ToolBox.call`` records every call (name,
arguments, the source IDs it returned) so the evaluator can audit what evidence was retrieved.
"""
from __future__ import annotations

import ast
import json
import operator
from datetime import date, timedelta

from .data import DataStore
from .media import fmt_ts, video_info
from .metrics import CaseEvidence, _r, meets

# ---------------------------------------------------------------------- schemas (JSON Schema)
REQUEST_RULES_SCHEMA = {
    "type": "object",
    "description": "Rules stated in the request text that the data columns do not carry. Omit keys that do not apply.",
    "properties": {
        "min_confirmed_outcomes": {"type": "integer", "description": "e.g. 'require at least 10 confirmed outcomes before funding'"},
        "unit_value_usd": {"type": "number", "description": "contribution per qualifying outcome if stated in text and not in outcome_value_usd"},
        "unit_value_usd_by_ad": {"type": "object", "description": "per-ad contribution per qualifying outcome, e.g. {\"ad_09\": 22, \"ad_11\": 25}"},
        "incentive_per_outcome_usd": {"type": "number", "description": "per-outcome incentive to subtract"},
        "single_full_budget_reservation": {"type": "boolean", "description": "true when reservations are full-budget alternatives (fund at most one)"},
        "excluded_scope_ids": {"type": "array", "items": {"type": "string"}, "description": "scopes the request closes/excludes"},
        "excluded_ad_ids": {"type": "array", "items": {"type": "string"}},
        "budget_override_usd": {"type": "number", "description": "only if the request says to commit a different amount than budget_usd"},
        "test_cost_per_arm_usd": {"type": "number", "description": "price per test arm if the request prices a test"},
        "test_arms": {"type": "integer"},
        "test_fees_usd": {"type": "number", "description": "one-time test fees"},
        "test_delivery_days": {"type": "integer"},
        "test_reporting_days": {"type": "integer"},
        "test_result_needed_by": {"type": "string", "description": "YYYY-MM-DD if the request gives a date the test result is needed"},
    },
}

TOOL_SPECS = [
    {
        "name": "get_campaign_brief",
        "description": "Return the client's campaign brief (goal, audience, qualifying outcome, primary metric definition, budget, testing allowance, deadline).",
        "parameters": {"type": "object", "properties": {"campaign_id": {"type": "string"}}, "required": ["campaign_id"]},
    },
    {
        "name": "list_scopes",
        "description": "List the markets/audiences/placements attached to this request with eligibility, scope spend caps, language, device/OS, and any ad-specific spend limits visible at the cutoff.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "query_performance",
        "description": "Per (ad, scope) performance at the cutoff: deliveries, spend, impressions, clicks, funnel counts, qualifying outcomes for the request's success_event, primary metric, secondary metric with numerator/denominator and limit check, report IDs, pending/unavailable notes, and whether the cell is fundable. Optional filters.",
        "parameters": {
            "type": "object",
            "properties": {
                "scope_ids": {"type": "array", "items": {"type": "string"}},
                "ad_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": [],
        },
    },
    {
        "name": "get_reference_allocation",
        "description": "Deterministic verifier's allocation: rank fundable cells by efficiency on the client's objective and fill the budget under scope caps and ad limits. Pass request_rules extracted from the question (minimum confirmed outcomes, per-ad contribution values, per-outcome incentive, full-budget single reservation, excluded scopes/ads) so the verifier applies them exactly.",
        "parameters": {"type": "object", "properties": {"request_rules": REQUEST_RULES_SCHEMA}, "required": []},
    },
    {
        "name": "get_ab_tests",
        "description": "Completed A/B comparisons that involve this request's deliveries: design text (what changed, what was held fixed, assignment), and per-arm spend, outcomes, cost per outcome and secondary rate, with visibility at the cutoff.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_video_segments",
        "description": "Timestamped segment metrics for video deliveries in this request: playbacks at start/end, retention, CTA clicks and CTA clicks per 100 playbacks at segment start. Timestamps are from the start of the original video.",
        "parameters": {"type": "object", "properties": {"delivery_id": {"type": "string", "description": "optional; omit for all"}}, "required": []},
    },
    {
        "name": "inspect_creative",
        "description": "Inspect an ad's creative: exact copy, CTA label, media file, and a visual description of the image or the video with timestamps (what is shown when, on-screen text, product demo timing).",
        "parameters": {"type": "object", "properties": {"ad_id": {"type": "string"}}, "required": ["ad_id"]},
    },
    {
        "name": "get_peer_ads",
        "description": "Peer/competitor ads linked to this client's campaign, with copy, CTA, media and their delivery results and measurement definitions (benchmark only; check comparability).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "plan_test_feasibility",
        "description": "Cost and timing check for a proposed A/B test: total cost = arms x cost_per_arm + fees, compared to the budget left after rollout; and whether delivery + reporting days finish by the result deadline.",
        "parameters": {
            "type": "object",
            "properties": {
                "cost_per_arm_usd": {"type": "number"},
                "arms": {"type": "integer"},
                "one_time_fees_usd": {"type": "number"},
                "rollout_allocated_usd": {"type": "number", "description": "sum of your recommended rollout allocations"},
                "delivery_days": {"type": "integer"},
                "reporting_days": {"type": "integer"},
                "start_date": {"type": "string", "description": "YYYY-MM-DD, defaults to as_of"},
                "result_needed_by": {"type": "string", "description": "YYYY-MM-DD if the request gives one"},
            },
            "required": ["cost_per_arm_usd", "arms", "rollout_allocated_usd"],
        },
    },
    {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression exactly (e.g. '100*3/25', '(58+64)/(16+9)'). Use for any number you put in the plan that is not already given by a tool.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv}


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max", "round", "abs"):
            return {"min": min, "max": max, "round": round, "abs": abs}[n.func.id](*[ev(a) for a in n.args])
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr.replace(",", "") if expr.count(",") and "(" not in expr else expr, mode="eval"))


def played_window(store, delivery_id: str) -> dict | None:
    """The part of the original video that actually played in a delivery = span of its segment reports."""
    segs = store.segments_by_delivery.get(delivery_id, [])
    if not segs:
        return None
    a, b = min(s["segment_start_ms"] for s in segs), max(s["segment_end_ms"] for s in segs)
    return {"start_ms": a, "end_ms": b, "window": f"{fmt_ts(a)}-{fmt_ts(b)}", "seconds": round((b - a) / 1000, 2)}


class ToolBox:
    def __init__(self, store: DataStore, req: dict, describer=None):
        self.store = store
        self.req = req
        self.ev = CaseEvidence(store, req)
        self.describer = describer  # callable(ad_id) -> dict, provided by the runtime (vision model + cache)
        self.calls: list[dict] = []
        self.retrieved_ids: set[str] = set()

    # -------------------------------------------------------------- dispatcher
    def call(self, name: str, args: dict | None, caller: str = "model") -> str:
        args = args or {}
        fn = getattr(self, f"t_{name}", None)
        try:
            if fn is None:
                raise ValueError(f"unknown tool {name}")
            result = fn(**args)
            err = None
        except Exception as e:  # tool errors go back to the model
            result, err = {"error": f"{type(e).__name__}: {e}"}, str(e)
        text = json.dumps(result, ensure_ascii=False, default=str)
        ids = sorted(_collect_ids(result))
        self.retrieved_ids.update(ids)
        self.calls.append({"tool": name, "args": args, "caller": caller, "error": err,
                           "returned_ids": ids, "result_chars": len(text)})
        return text

    # -------------------------------------------------------------- tools
    def t_get_campaign_brief(self, campaign_id: str | None = None):
        cid = campaign_id or self.req["campaign_id"]
        b = self.store.briefs.get(cid)
        if not b:
            raise ValueError(f"no brief for {cid}")
        return {"campaign_id": cid, "source": b["file"], "brief": b["text"]}

    def t_list_scopes(self):
        ev = self.ev
        out = []
        for s in ev.scopes:
            lims = [
                {"limit_id": l["limit_id"], "ad_id": l["ad_id"], "max_spend_usd": l["max_spend_usd"],
                 "remaining_capacity": l["remaining_capacity"], "effective_on": l["effective_on"],
                 "reported_on": l["reported_on"], "reason": l["reason"]}
                for (ad, sid), l in sorted(ev.limits.items()) if sid == s["scope_id"]
            ]
            later = [l["limit_id"] for l in self.store.limits_by_scope.get(s["scope_id"], []) if l["reported_on"] > ev.as_of]
            out.append({**{k: s[k] for k in ("scope_id", "country", "region", "audience", "platform", "channel",
                                              "device", "os", "language", "age_band", "eligible", "max_spend_usd")},
                        "ad_limits_visible": lims, "ad_limits_published_after_cutoff": later})
        return {"case_id": ev.case_id, "as_of": ev.as_of, "budget_usd": ev.budget, "scopes": out}

    def t_query_performance(self, scope_ids=None, ad_ids=None):
        ev = self.ev
        rows = ev.cell_table()
        if scope_ids:
            rows = [r for r in rows if r["scope_id"] in scope_ids]
        if ad_ids:
            rows = [r for r in rows if r["ad_id"] in ad_ids]
        deliveries = []
        for d in ev.deliveries:
            if (scope_ids and d["scope_id"] not in scope_ids) or (ad_ids and d["ad_id"] not in ad_ids):
                continue
            o = ev.delivery_outcome(d)
            deliveries.append({
                **{k: d[k] for k in ("delivery_id", "scope_id", "ad_id", "delivery_date", "impressions", "clicks",
                                     "interactions", "video_starts", "spend_usd")},
                "ctr_pct": _r(100 * d["clicks"] / d["impressions"]) if d["impressions"] else None,
                "ran_after_cutoff": d["delivery_date"] > ev.as_of,
                "played_window": played_window(self.store, d["delivery_id"]),
                "outcome_definition": o["definition"],
                "other_events": {k: v["count"] for k, v in o["other_events"].items()},
            })
        return {"objective": ev.objective, "success_event": ev.event, "secondary_metric": ev.sec_metric,
                "secondary_rule": f"{ev.op} {ev.limit}%", "cells": rows, "deliveries": deliveries}

    def t_get_reference_allocation(self, request_rules: dict | None = None):
        ev = CaseEvidence(self.store, self.req, request_rules) if request_rules else self.ev
        ref = ev.reference_allocation()
        ref["method"] = ("fundable = eligible scope with cap > 0, confirmed outcomes and a confirmed secondary metric that "
                         "meets the limit; ranked by outcomes per $ (or net value per $); filled in order up to "
                         "min(remaining budget, scope room, ad limit)")
        return ref

    def _arm_metrics(self, d: dict) -> dict:
        ev = self.ev
        o = ev.delivery_outcome(d)
        s = ev.delivery_secondary(d)
        rate = _r(100 * s["num"] / s["den"]) if s["status"] == "confirmed" and s["den"] else None
        return {"delivery_id": d["delivery_id"], "ad_id": d["ad_id"], "scope_id": d["scope_id"],
                "delivery_date": d["delivery_date"], "spend_usd": d["spend_usd"], "impressions": d["impressions"],
                "clicks": d["clicks"], "outcomes": o["count"], "outcome_status": o["status"], "outcome_ref": o["ref"],
                "cost_per_outcome": _r(d["spend_usd"] / o["count"]) if o["count"] else None,
                "secondary_numerator": s["num"], "secondary_denominator": s["den"], "secondary_pct": rate,
                "secondary_status": s["status"], "secondary_ref": s["ref"],
                "meets_limit": None if rate is None else bool(meets(rate, ev.op, ev.limit))}

    def t_get_ab_tests(self):
        ev = self.ev
        dids = {d["delivery_id"] for d in ev.deliveries}
        comps = sorted({a["comparison_id"] for did in dids for a in self.store.ab_by_delivery.get(did, [])})
        out = []
        for cid in comps:
            rows = self.store.ab_by_comparison[cid]
            visible = all(r["reported_on"] <= ev.as_of for r in rows)
            arms = {}
            for r in sorted(rows, key=lambda r: (r["arm_id"], r["delivery_id"])):
                d = self.store.delivery_by_id[r["delivery_id"]]
                arm = arms.setdefault(r["arm_id"], {"arm_id": r["arm_id"], "assignment_method": r["assignment_method"],
                                                     "changed_element": r["changed_element"], "held_fixed": r["held_fixed"],
                                                     "reported_on": r["reported_on"], "deliveries": []})
                arm["deliveries"].append(self._arm_metrics(d))
            for arm in arms.values():
                ds = arm["deliveries"]
                if len(ds) > 1:
                    sp = sum(x["spend_usd"] for x in ds)
                    oc = [x["outcomes"] for x in ds]
                    num = [x["secondary_numerator"] for x in ds]
                    den = [x["secondary_denominator"] for x in ds]
                    arm["pooled"] = {
                        "spend_usd": sp,
                        "outcomes": sum(oc) if None not in oc else None,
                        "cost_per_outcome": _r(sp / sum(oc)) if None not in oc and sum(oc) else None,
                        "secondary_pct": _r(100 * sum(num) / sum(den)) if None not in num and None not in den and sum(den) else None,
                    }
            out.append({"comparison_id": cid, "visible_at_cutoff": visible, "arms": list(arms.values())})
        return {"as_of": ev.as_of, "comparisons": out,
                "note": "Credit a specific element only if the comparison isolates it (check held_fixed)."}

    def t_get_video_segments(self, delivery_id: str | None = None):
        ev = self.ev
        out = []
        for d in ev.deliveries:
            if delivery_id and d["delivery_id"] != delivery_id:
                continue
            segs = self.store.segments_by_delivery.get(d["delivery_id"], [])
            if not segs:
                continue
            ad = self.store.ad_by_id.get(d["ad_id"], {})
            rows = []
            for s in segs:
                vis = s["reported_on"] <= ev.as_of
                p0, p1 = s["playbacks_at_start"], s["playbacks_at_end"]
                rows.append({
                    "segment_report_id": s["segment_report_id"], "window": f"{fmt_ts(s['segment_start_ms'])}-{fmt_ts(s['segment_end_ms'])}",
                    "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
                    "playbacks_at_start": p0, "playbacks_at_end": p1,
                    "retention_pct": _r(100 * p1 / p0) if p0 else None,
                    "cta_clicks": s["cta_clicks"],
                    "cta_clicks_per_100_playbacks_at_start": _r(100 * s["cta_clicks"] / p0) if p0 and s["cta_clicks"] is not None else None,
                    "reported_on": s["reported_on"], "visible_at_cutoff": vis,
                })
            out.append({"delivery_id": d["delivery_id"], "ad_id": d["ad_id"], "scope_id": d["scope_id"],
                        "media_path": ad.get("media_path"), "played_window": played_window(self.store, d["delivery_id"]),
                        "segments": rows})
        return {"videos": out}

    def t_inspect_creative(self, ad_id: str):
        ad = self.store.ad_by_id.get(ad_id)
        if not ad:
            raise ValueError(f"unknown ad {ad_id}")
        info = {"ad_id": ad_id, "brand": ad["brand"], "ad_source": ad["ad_source"], "ad_copy": ad["ad_copy"],
                "cta": ad["cta"], "media_path": ad["media_path"] or None}
        mp = ad["media_path"]
        if not mp:
            info["media"] = "no media attached (text-only ad)"
            return info
        p = self.store.media_abspath(mp)
        if p is None:
            info["media"] = "media file referenced but not found locally"
            return info
        if p.suffix.lower() in (".mp4", ".mov", ".webm"):
            info["video"] = video_info(p)
            pw = {d["delivery_id"]: played_window(self.store, d["delivery_id"]) for d in self.ev.deliveries if d["ad_id"] == ad_id}
            pw = {k: v for k, v in pw.items() if v}
            if pw:
                info["played_windows_in_this_request"] = pw
                info["note"] = "Only the footage inside a delivery's played window was actually served in that placement."
        if self.describer is not None:
            info["visual_description"] = self.describer(ad_id)
        else:
            info["visual_description"] = "vision model not configured; rely on copy and segment metrics"
        return info

    def t_get_peer_ads(self):
        ev = self.ev
        peers = [a for a in self.store.tables["ads"] if a["campaign_id"] == self.req["campaign_id"] and a["ad_source"] == "peer"]
        out = []
        for a in peers:
            ds = []
            for d in self.store.deliveries_by_ad.get(a["ad_id"], []):
                if d["delivery_date"] > ev.as_of:
                    continue
                s = self.store.scope_by_id.get(d["scope_id"], {})
                events = {}
                for o in self.store.outcomes_by_delivery.get(d["delivery_id"], []):
                    if o["reported_on"] <= ev.as_of:
                        events[o["event"]] = {"count": o["count"], "stage": o["stage"], "report_id": o["report_id"],
                                              "definition": o["measurement_definition"], "reported_on": o["reported_on"]}
                secs = [{"report_id": x["report_id"], "metric": x["metric"], "numerator": x["numerator"],
                         "denominator": x["denominator"], "window_days": x["window_days"]}
                        for x in self.store.secondary_by_delivery.get(d["delivery_id"], []) if x["reported_on"] <= ev.as_of]
                ds.append({"delivery_id": d["delivery_id"], "scope": {k: s.get(k) for k in ("scope_id", "country", "region", "audience", "platform", "channel")},
                           "delivery_date": d["delivery_date"], "spend_usd": d["spend_usd"], "impressions": d["impressions"],
                           "clicks": d["clicks"], "events": events, "secondary": secs})
            out.append({"ad_id": a["ad_id"], "brand": a["brand"], "ad_copy": a["ad_copy"], "cta": a["cta"],
                        "media_path": a["media_path"] or None, "deliveries": ds})
        return {"peer_ads": out, "note": "Peer results are benchmarks only when goal, audience and measurement window are comparable."}

    def t_plan_test_feasibility(self, cost_per_arm_usd, arms, rollout_allocated_usd, one_time_fees_usd=0,
                                delivery_days=None, reporting_days=None, start_date=None, result_needed_by=None):
        ev = self.ev
        est = float(cost_per_arm_usd) * int(arms) + float(one_time_fees_usd or 0)
        avail = ev.budget - float(rollout_allocated_usd)
        out = {"estimated_cost_usd": _r(est), "available_for_test_usd": _r(avail), "fits_budget": est <= avail + 1e-9,
               "shortfall_usd": _r(max(0.0, est - avail)), "surplus_usd": _r(max(0.0, avail - est))}
        if delivery_days is not None or reporting_days is not None:
            start = date.fromisoformat(start_date or ev.as_of)
            total = int(delivery_days or 0) + int(reporting_days or 0)
            ready = start + timedelta(days=total)
            out.update({"total_days": total, "result_ready_on": ready.isoformat()})
            if result_needed_by:
                out["fits_deadline"] = ready <= date.fromisoformat(result_needed_by)
        return out

    def t_calculate(self, expression: str):
        return {"expression": expression, "value": _r(safe_eval(expression), 4)}


def _collect_ids(obj, acc=None):
    """Collect dataset source IDs (scope_x, delivery_x, outcome-report_x, ...) present in a tool result."""
    acc = set() if acc is None else acc
    prefixes = ("scope_", "delivery_", "outcome-report_", "secondary-report_", "ad-limit_", "ab-test_",
                "video-segment_", "campaign_", "ad_")
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_ids(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _collect_ids(v, acc)
    elif isinstance(obj, str) and obj.startswith(prefixes) and " " not in obj and len(obj) < 40:
        acc.add(obj)
    return acc
