"""Deterministic verification and normalisation of a plan against the case evidence."""
from __future__ import annotations

import json
import re

from .metrics import CaseEvidence, _num

ID_RE = re.compile(r"^(scope|delivery|outcome-report|secondary-report|ad-limit|ab-test|video-segment|ad|campaign|case|limit)[_-]?\w*")


def _alloc_key(a):
    return (a["ad_variant_id"], a["scope"]["scope_id"])


def norm_allocs(allocs) -> list[dict]:
    out = []
    for a in allocs or []:
        try:
            ad = str(a.get("ad_variant_id") or a.get("ad_id"))
            sc = a.get("scope")
            sid = sc.get("scope_id") if isinstance(sc, dict) else (sc or a.get("scope_id"))
            amt = float(a.get("allocation_usd") or 0)
        except Exception:
            continue
        if amt <= 0:
            continue
        out.append({"ad_variant_id": ad, "scope": {"scope_id": str(sid)}, "allocation_usd": _num(round(amt, 2))})
    # merge duplicates
    merged: dict = {}
    for a in out:
        k = _alloc_key(a)
        if k in merged:
            merged[k]["allocation_usd"] = _num(round(merged[k]["allocation_usd"] + a["allocation_usd"], 2))
        else:
            merged[k] = a
    return list(merged.values())


def check_allocations(ev: CaseEvidence, allocs: list[dict]) -> list[str]:
    problems = []
    total = 0.0
    per_scope: dict[str, float] = {}
    for a in allocs:
        ad, sid, amt = a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])
        total += amt
        if sid not in ev.scope_ids:
            problems.append(f"{sid} is not a scope of {ev.case_id}")
            continue
        adrow = ev.store.ad_by_id.get(ad)
        if adrow is None:
            problems.append(f"{ad} does not exist")
            continue
        cell = ev.cells.get((ad, sid))
        if cell is None:
            problems.append(f"{ad} has no delivery evidence in {sid} at the cutoff")
            continue
        ok, why = ev.qualification(cell)
        if not ok:
            problems.append(f"{ad} in {sid} is not fundable: {why}")
        cap = ev.ad_cap(ad, sid)
        if amt > cap + 1e-6:
            problems.append(f"{ad} in {sid}: ${amt} exceeds ad-specific limit ${cap}")
        per_scope[sid] = per_scope.get(sid, 0.0) + amt
    for sid, used in per_scope.items():
        cap = ev.scope_cap(sid)
        if used > cap + 1e-6:
            problems.append(f"{sid}: ${used} exceeds scope cap ${cap}")
    if total > ev.budget + 1e-6:
        problems.append(f"total ${round(total, 2)} exceeds budget ${ev.budget}")
    return problems


def same_allocation(a: list[dict], b: list[dict]) -> bool:
    f = lambda L: sorted((x["ad_variant_id"], x["scope"]["scope_id"], round(float(x["allocation_usd"]), 2)) for x in L)
    return f(a) == f(b)


def build_decision_metrics(ev: CaseEvidence, plan_dm: list[dict], allocs: list[dict]) -> list[dict]:
    """Fill verified primary/secondary values for every cell the agent cited plus every funded cell."""
    wanted: list[tuple[str, str]] = []
    extras: dict[tuple[str, str], dict] = {}
    for d in plan_dm or []:
        try:
            sc = d.get("scope")
            k = (str(d.get("ad_variant_id")), str(sc.get("scope_id") if isinstance(sc, dict) else sc))
        except Exception:
            continue
        if k not in wanted:
            wanted.append(k)
        ex = {}
        if isinstance(d.get("extra"), dict):
            ex.update(d["extra"])
        if d.get("note"):
            ex["note"] = d["note"]
        extras[k] = ex
    for a in allocs:
        k = _alloc_key(a)
        if k not in wanted:
            wanted.append(k)
    out = []
    for k in wanted:
        cell = ev.cells.get(k)
        if cell is None:
            continue
        p = ev.primary(cell)
        s = ev.secondary(cell)
        prim = {"name": p["name"], "value": p["value"], "unit": p["unit"], "status": p["status"]}
        for extra_key in ("net_contribution_usd", "outcomes_per_100_usd"):
            if extra_key in p:
                prim[extra_key] = p[extra_key]
        sec = {"name": s["name"], "value": s["value"], "unit": "percent", "status": s["status"],
               "operator": s["operator"], "limit": s["limit"], "meets_limit": s["meets_limit"],
               "numerator": s["numerator"], "denominator": s["denominator"]}
        row = {"ad_variant_id": k[0], "scope": {"scope_id": k[1]},
               "spend_usd": _num(cell.spend), "qualifying_outcomes": cell.outcomes,
               "delivery_ids": [d["delivery_id"] for d in cell.deliveries],
               "primary": prim, "secondary": sec}
        if "margin_pp" in s:
            row["secondary_margin_pp"] = s["margin_pp"]
        if extras.get(k):
            row["extra"] = extras[k]
        out.append(row)
    return out


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return [i for i in x if isinstance(i, dict)]
    if isinstance(x, dict):
        return [x]
    return []


def clean_comparisons(ev: CaseEvidence, comps) -> tuple[list[dict], list[str]]:
    out, problems = [], []
    known = ev.store.ab_by_comparison
    for c in _as_list(comps):
        c = dict(c)
        for junk in ("visible_at_cutoff", "deliveries"):
            c.pop(junk, None)
        for k in [k for k, v in c.items() if v is None and k != "comparison_id"]:
            c.pop(k)
        for k in ("arms", "varied", "held_fixed"):
            v = c.get(k)
            if v is None:
                c[k] = []
            elif not isinstance(v, list):
                c[k] = [str(v)]
            else:
                items = []
                for i in v:
                    if isinstance(i, dict):
                        i = i.get("arm_id") or i.get("name") or i.get("label") or json.dumps(i)[:120]
                    items.append(str(i))
                c[k] = items
        st = str(c.get("status", "")).lower()
        if c.get("comparison_id") in known and st != "proposed":
            st = c["status"] = "analyzed"
        elif st != "analyzed" and isinstance(c.get("comparison_id"), str) and c["comparison_id"] not in known:
            c["comparison_id"] = None
        if st == "analyzed":
            cid = c.get("comparison_id")
            if cid not in known:
                problems.append(f"comparison {cid} does not exist; analyzed comparisons need a recorded comparison_id")
                continue
            if any(r["reported_on"] > ev.as_of for r in known[cid]):
                problems.append(f"comparison {cid} was reported after the cutoff and cannot be used")
                continue
            arm_ids = {r["arm_id"] for r in known[cid]}
            if not set(c["arms"]) <= arm_ids:
                c["arms"] = sorted(arm_ids)
        else:
            c["status"] = "proposed"
            c["comparison_id"] = None
            if not c.get("decision_rule"):
                problems.append("a proposed comparison is missing its decision_rule")
        out.append(c)
    return out, problems


def clean_evidence_refs(ev: CaseEvidence, refs, retrieved: set[str]) -> list[dict]:
    store = ev.store
    valid_prefix_sets = {
        "scope_": store.scope_by_id, "delivery_": store.delivery_by_id, "ad_": store.ad_by_id,
        "ab-test_": store.ab_by_comparison,
    }
    report_ids = {r["report_id"]: r for r in store.tables["outcome_reports"]}
    report_ids.update({r["report_id"]: r for r in store.tables["secondary_reports"]})
    seg_ids = {r["segment_report_id"]: r for r in store.tables["video_segment_metrics"]}
    lim_ids = {r["limit_id"]: r for r in store.tables["ad_limits"]}
    out, seen = [], set()
    for r in _as_list(refs):
        sid = str(r.get("source_id", "")).strip()
        if not sid or sid in seen:
            continue
        ok = False
        if sid == ev.case_id or sid == ev.req["campaign_id"] or sid.startswith("campaign_briefs/"):
            ok = True
        elif sid in report_ids:
            ok = report_ids[sid]["reported_on"] <= ev.as_of
        elif sid in seg_ids:
            ok = seg_ids[sid]["reported_on"] <= ev.as_of
        elif sid in lim_ids:
            ok = lim_ids[sid]["reported_on"] <= ev.as_of
        else:
            for p, tbl in valid_prefix_sets.items():
                if sid.startswith(p) and sid in tbl:
                    ok = True
        if not ok:
            continue
        seen.add(sid)
        out.append({"source_id": sid, "detail": str(r.get("detail", ""))[:400]})
    if ev.case_id not in seen:
        out.insert(0, {"source_id": ev.case_id, "detail": f"Request: ${_num(ev.budget)} budget, objective {ev.objective}, secondary {ev.sec_metric} {ev.op} {ev.limit}%, cutoff {ev.as_of}."})
    return out


def ensure_funded_refs(ev: CaseEvidence, refs: list[dict], allocs: list[dict]) -> list[dict]:
    """Make sure every funded cell cites its scope, outcome report, secondary report and ad limit."""
    have = {r["source_id"] for r in refs}
    add = []
    for a in allocs:
        ad, sid = a["ad_variant_id"], a["scope"]["scope_id"]
        c = ev.cells.get((ad, sid))
        s = ev.store.scope_by_id.get(sid, {})
        if sid not in have:
            add.append({"source_id": sid, "detail": f"Eligible {s.get('region')} placement for {s.get('audience')}; scope cap ${_num(s.get('max_spend_usd'))}."})
        if c is None:
            continue
        for r in c.outcome_refs:
            if r not in have:
                add.append({"source_id": r, "detail": f"{ad} in {sid}: {c.outcomes} qualifying {ev.event} on ${_num(c.spend)} spend."})
        for r in c.sec_refs:
            if r not in have:
                add.append({"source_id": r, "detail": f"{ad} in {sid}: {ev.sec_metric} {c.sec_num} of {c.sec_den}."})
        lim = ev.limits.get((ad, sid))
        if lim and lim["limit_id"] not in have:
            add.append({"source_id": lim["limit_id"], "detail": f"{ad} in {sid} capped at ${_num(lim['max_spend_usd'])}: {lim['reason']}"})
        have.update(x["source_id"] for x in add)
    return refs + add


def finalize(ev: CaseEvidence, plan: dict, retrieved: set[str]) -> tuple[dict, dict]:
    """Return (output_row_fields, verification_report). Request rules extracted by the model are applied."""
    if plan.get("request_rules"):
        ev = CaseEvidence(ev.store, ev.req, plan.get("request_rules"))
    allocs = norm_allocs(plan.get("allocations"))
    report = {"allocation_problems": check_allocations(ev, allocs), "request_rules": ev.rules}
    ref = ev.reference_allocation()
    report["matches_reference"] = same_allocation(allocs, ref["allocations"])
    comps, cprobs = clean_comparisons(ev, plan.get("comparisons"))
    report["comparison_problems"] = cprobs
    total_alloc = sum(float(a["allocation_usd"]) for a in allocs)
    r = ev.rules
    if r.get("test_cost_per_arm_usd") is not None:
        from datetime import date, timedelta
        for c in comps:
            if c.get("status") != "proposed":
                continue
            arms = int(r.get("test_arms") or max(2, len(c.get("arms") or [])))
            est = arms * r["test_cost_per_arm_usd"] + float(r.get("test_fees_usd") or 0)
            avail = ev.budget - total_alloc
            c["estimated_cost_usd"] = _num(round(est, 2))
            c["available_for_test_usd"] = _num(round(avail, 2))
            c["fits_budget"] = est <= avail + 1e-9
            if est > avail + 1e-9:
                c["shortfall_usd"] = _num(round(est - avail, 2))
            if r.get("test_result_needed_by") and (r.get("test_delivery_days") is not None or r.get("test_reporting_days") is not None):
                ready = date.fromisoformat(ev.as_of) + timedelta(days=int((r.get("test_delivery_days") or 0) + (r.get("test_reporting_days") or 0)))
                c["result_ready_on"] = ready.isoformat()
                c["fits_deadline"] = ready <= date.fromisoformat(r["test_result_needed_by"])
    creative = _as_list(plan.get("creative_recommendations"))
    for c in creative:
        if "ad_variant_id" not in c:
            c["ad_variant_id"] = None
    total = sum(float(a["allocation_usd"]) for a in allocs)
    row = {
        "case_id": ev.case_id,
        "allocations_json": allocs,
        "unallocated_budget_usd": _num(round(ev.budget - total, 2)),
        "decision_metrics_json": build_decision_metrics(ev, plan.get("decision_metrics"), allocs),
        "creative_recommendations_json": creative,
        "comparisons_json": comps,
        "evidence_refs_json": ensure_funded_refs(ev, clean_evidence_refs(ev, plan.get("evidence_refs"), retrieved), allocs),
        "rationale": " ".join(str(plan.get("rationale", "")).split()),
    }
    return row, report
