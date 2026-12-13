"""Deterministic evidence + metric layer.

The LLM never does arithmetic on raw rows. This module rebuilds, for one request and its
``as_of`` cutoff, every (ad, scope) cell with:
  * the snapshot of each report that was visible at the cutoff (latest ``reported_on <= as_of``)
  * status: confirmed / pending / unavailable
  * primary metric (cost per outcome, net value per $, or confirmed outcomes)
  * secondary metric (rate in percent), the limit check and a margin
  * caps: scope eligibility, scope max spend, ad-specific limits
It also produces a *reference allocation* (greedy fill by efficiency under all caps) that the
agent is shown as a baseline and that the validator falls back to when no model is available.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data import DataStore


def _r(x, n=2):
    return None if x is None else round(float(x), n)


def meets(value, op, limit):
    if value is None or limit is None:
        return None
    eps = 1e-9
    return {
        "<=": value <= limit + eps,
        "<": value < limit - eps,
        ">=": value >= limit - eps,
        ">": value > limit + eps,
        "=": abs(value - limit) <= eps,
    }.get(op.strip(), None)


def snapshot(reports: list[dict], as_of: str, key_field: str | None = None, key=None) -> dict:
    """Latest report visible at the cutoff + any later report (for 'pending until' notes)."""
    rows = [r for r in reports if key_field is None or r.get(key_field) == key]
    visible = sorted([r for r in rows if r["reported_on"] <= as_of], key=lambda r: r["reported_on"])
    later = sorted([r for r in rows if r["reported_on"] > as_of], key=lambda r: r["reported_on"])
    return {"latest": visible[-1] if visible else None, "visible": visible, "later": later}


@dataclass
class Cell:
    ad_id: str
    scope_id: str
    deliveries: list[dict] = field(default_factory=list)
    spend: float = 0.0
    outcomes: int | None = None
    outcome_status: str = "unavailable"
    outcome_refs: list[str] = field(default_factory=list)
    outcome_note: str = ""
    sec_num: int | None = None
    sec_den: int | None = None
    sec_status: str = "unavailable"
    sec_refs: list[str] = field(default_factory=list)
    sec_note: str = ""
    funnel: dict = field(default_factory=dict)


class CaseEvidence:
    """All evidence for one request, computed against its cutoff."""

    def __init__(self, store: DataStore, req: dict, rules: dict | None = None):
        self.store = store
        self.req = req
        self.rules = normalize_rules(rules)
        self.as_of = req["as_of"]
        self.case_id = req["case_id"]
        self.objective = req["objective"]
        self.event = req["success_event"]
        self.sec_metric = req["secondary_metric"]
        self.op = (req.get("secondary_operator") or "<=").strip()
        self.limit = req.get("secondary_limit_pct")
        self.budget = float(req.get("budget_usd") or 0)
        self.value = req.get("outcome_value_usd")
        self.incentive = req.get("incentive_cost_usd")
        self.scopes = sorted(store.scopes_by_case.get(self.case_id, []), key=lambda s: s["scope_id"])
        self.scope_ids = [s["scope_id"] for s in self.scopes]
        self.deliveries = sorted(
            [d for sid in self.scope_ids for d in store.deliveries_by_scope.get(sid, [])],
            key=lambda d: (d["scope_id"], d["ad_id"], d["delivery_id"]),
        )
        self.future_deliveries = [d for d in self.deliveries if d["delivery_date"] > self.as_of]
        self.cells = self._build_cells()
        self.limits = self._limits()

    # ------------------------------------------------------------------ per delivery
    def delivery_outcome(self, d: dict) -> dict:
        reps = self.store.outcomes_by_delivery.get(d["delivery_id"], [])
        snap = snapshot(reps, self.as_of, "event", self.event)
        latest = snap["latest"]
        res = {"count": None, "status": "unavailable", "ref": None, "note": "", "definition": None}
        if latest is not None:
            res["ref"] = latest["report_id"]
            res["definition"] = latest.get("measurement_definition")
            if latest["count"] is None:
                res["status"] = "pending"
                res["note"] = f"outcome count pending, settles {latest['settles_on']}"
            else:
                res["count"] = latest["count"]
                res["status"] = "confirmed"
        elif snap["later"]:
            res["status"] = "pending"
            res["note"] = f"first outcome report published {snap['later'][0]['reported_on']} (after cutoff)"
        else:
            res["note"] = f"no '{self.event}' report for this delivery"
        funnel = {}
        for r in reps:
            if r["event"] != self.event and r["reported_on"] <= self.as_of:
                prev = funnel.get(r["event"])
                if prev is None or r["reported_on"] > prev["reported_on"]:
                    funnel[r["event"]] = r
        res["other_events"] = {
            k: {"count": v["count"], "stage": v["stage"], "report_id": v["report_id"],
                "definition": v.get("measurement_definition")}
            for k, v in funnel.items()
        }
        return res

    def delivery_secondary(self, d: dict) -> dict:
        reps = self.store.secondary_by_delivery.get(d["delivery_id"], [])
        snap = snapshot(reps, self.as_of, "metric", self.sec_metric)
        latest = snap["latest"]
        res = {"num": None, "den": None, "status": "unavailable", "ref": None, "note": "", "window_days": None}
        if latest is not None:
            res["ref"] = latest["report_id"]
            res["den"] = latest["denominator"]
            res["window_days"] = latest["window_days"]
            if latest["numerator"] is None:
                res["status"] = "pending"
                res["note"] = f"secondary review pending, settles {latest['settles_on']}"
            elif not latest["denominator"]:
                res["note"] = "denominator is zero"
            else:
                res["num"] = latest["numerator"]
                res["status"] = "confirmed"
        elif snap["later"]:
            res["status"] = "pending"
            res["note"] = f"secondary report first published {snap['later'][0]['reported_on']} (after cutoff)"
        else:
            res["note"] = f"no '{self.sec_metric}' report for this delivery"
        return res

    # ------------------------------------------------------------------ cells
    def _build_cells(self) -> dict[tuple[str, str], Cell]:
        cells: dict[tuple[str, str], Cell] = {}
        for d in self.deliveries:
            if d["delivery_date"] > self.as_of:
                continue
            key = (d["ad_id"], d["scope_id"])
            c = cells.setdefault(key, Cell(ad_id=d["ad_id"], scope_id=d["scope_id"]))
            c.deliveries.append(d)
        for c in cells.values():
            outs = [self.delivery_outcome(d) for d in c.deliveries]
            secs = [self.delivery_secondary(d) for d in c.deliveries]
            c.spend = sum(float(d["spend_usd"]) for d in c.deliveries)
            c.outcome_refs = [o["ref"] for o in outs if o["ref"]]
            c.sec_refs = [s["ref"] for s in secs if s["ref"]]
            if all(o["status"] == "confirmed" for o in outs):
                c.outcomes = sum(o["count"] for o in outs)
                c.outcome_status = "confirmed"
            elif any(o["status"] == "pending" for o in outs):
                c.outcome_status = "pending"
            c.outcome_note = "; ".join(o["note"] for o in outs if o["note"])
            if all(s["status"] == "confirmed" for s in secs):
                c.sec_num = sum(s["num"] for s in secs)
                c.sec_den = sum(s["den"] for s in secs)
                c.sec_status = "confirmed"
            else:
                c.sec_status = "pending" if any(s["status"] == "pending" for s in secs) else "unavailable"
                dens = [s["den"] for s in secs if s["den"]]
                c.sec_den = sum(dens) if dens else None
            c.sec_note = "; ".join(s["note"] for s in secs if s["note"])
            fun = {}
            for o in outs:
                for k, v in o["other_events"].items():
                    if v["count"] is not None:
                        fun[k] = fun.get(k, 0) + v["count"]
            c.funnel = fun
        return cells

    def _limits(self) -> dict[tuple[str, str], dict]:
        out = {}
        for sid in self.scope_ids:
            for l in self.store.limits_by_scope.get(sid, []):
                if l["reported_on"] > self.as_of:
                    continue
                k = (l["ad_id"], sid)
                if k not in out or l["reported_on"] >= out[k]["reported_on"]:
                    out[k] = l
        return out

    # ------------------------------------------------------------------ metrics
    def unit_net_value(self, ad_id: str) -> float:
        by_ad = self.rules.get("unit_value_usd_by_ad") or {}
        v = by_ad.get(ad_id, self.rules.get("unit_value_usd", self.value))
        inc = self.rules.get("incentive_per_outcome_usd", self.incentive)
        return float(v or 0) - float(inc or 0)

    def primary(self, c: Cell) -> dict:
        if self.objective == "net_value":
            name, unit = "net_value_per_usd", "USD per USD"
        elif self.objective == "max_confirmed_outcomes":
            name, unit = "confirmed_outcomes", "count"
        else:
            name, unit = "cost_per_outcome", "USD"
        out = {"name": name, "unit": unit, "status": c.outcome_status, "value": None}
        if c.outcome_status != "confirmed":
            return out
        if self.objective == "net_value":
            v = self.unit_net_value(c.ad_id)
            net = c.outcomes * v - c.spend
            out["value"] = _r(net / c.spend, 4) if c.spend else None
            out["net_contribution_usd"] = _r(net)
            out["gross_value_usd"] = _r(c.outcomes * v)
        elif self.objective == "max_confirmed_outcomes":
            out["value"] = c.outcomes
            out["outcomes_per_100_usd"] = _r(100 * c.outcomes / c.spend) if c.spend else None
        else:
            out["value"] = _r(c.spend / c.outcomes) if c.outcomes else None
            if not c.outcomes:
                out["status"] = "unavailable"
        return out

    def secondary(self, c: Cell) -> dict:
        val = None
        if c.sec_status == "confirmed" and c.sec_den:
            val = 100.0 * c.sec_num / c.sec_den
        m = meets(val, self.op, self.limit) if val is not None else None
        out = {
            "name": self.sec_metric, "value": _r(val), "unit": "percent", "status": c.sec_status,
            "operator": self.op, "limit": self.limit, "meets_limit": m,
            "numerator": c.sec_num, "denominator": c.sec_den,
        }
        if val is not None and self.limit is not None:
            out["margin_pp"] = _r(self.limit - val if self.op.startswith("<") else val - self.limit)
            # sensitivity: one more bad event (or one fewer good one) in the same cohort
            if self.op.startswith("<"):
                out["if_one_more_event_pct"] = _r(100.0 * (c.sec_num + 1) / c.sec_den)
                # largest numerator still within the limit for this denominator
                out["max_events_within_limit"] = math.floor(self.limit * c.sec_den / 100 + 1e-9) if self.op == "<=" else math.ceil(self.limit * c.sec_den / 100) - 1
            else:
                out["if_one_fewer_success_pct"] = _r(100.0 * (c.sec_num - 1) / c.sec_den)
        return out

    def efficiency(self, c: Cell) -> float | None:
        """Higher is better; used only to rank qualifying cells."""
        if c.outcome_status != "confirmed" or not c.spend:
            return None
        if self.objective == "net_value":
            v = self.unit_net_value(c.ad_id)
            return (c.outcomes * v - c.spend) / c.spend
        if not c.outcomes:
            return None
        return c.outcomes / c.spend

    def scope_cap(self, scope_id: str) -> float:
        s = self.store.scope_by_id[scope_id]
        if not s.get("eligible"):
            return 0.0
        cap = s.get("max_spend_usd")
        return float(cap) if cap is not None else float("inf")

    def ad_cap(self, ad_id: str, scope_id: str) -> float:
        l = self.limits.get((ad_id, scope_id))
        if l is None or l.get("max_spend_usd") is None:
            return float("inf")
        return float(l["max_spend_usd"])

    def qualification(self, c: Cell) -> tuple[bool, str]:
        s = self.store.scope_by_id[c.scope_id]
        ad = self.store.ad_by_id.get(c.ad_id, {})
        if ad.get("ad_source") == "peer":
            return False, "peer ad (benchmark only, not fundable)"
        if c.scope_id in self.rules.get("excluded_scope_ids", []):
            return False, "scope excluded by the request"
        if c.ad_id in self.rules.get("excluded_ad_ids", []):
            return False, "ad excluded by the request"
        if not s.get("eligible"):
            return False, "scope not eligible for this booking"
        if self.scope_cap(c.scope_id) <= 0:
            return False, "scope spend cap is $0"
        if self.ad_cap(c.ad_id, c.scope_id) <= 0:
            return False, "ad-specific limit is $0"
        p = self.primary(c)
        if p["status"] != "confirmed" or p["value"] is None:
            return False, f"primary outcome {p['status']}"
        if self.objective != "net_value" and not c.outcomes:
            return False, "no qualifying outcomes"
        mo = self.rules.get("min_confirmed_outcomes")
        if mo and (c.outcomes or 0) < mo:
            return False, f"only {c.outcomes} confirmed outcomes, request requires at least {mo}"
        sec = self.secondary(c)
        if sec["status"] != "confirmed":
            return False, f"secondary metric {sec['status']}"
        if not sec["meets_limit"]:
            return False, f"secondary {sec['value']}% fails {self.op} {self.limit}%"
        if self.objective == "net_value" and (p.get("net_contribution_usd") or 0) <= 0:
            return False, "non-positive net contribution"
        return True, "qualifies"

    # ------------------------------------------------------------------ reference allocation
    def reference_allocation(self) -> dict:
        budget = float(self.rules.get("budget_override_usd") if self.rules.get("budget_override_usd") is not None else self.budget)
        if self.rules.get("single_full_budget_reservation"):
            return self._single_reservation(budget)
        ranked = []
        for c in self.cells.values():
            ok, why = self.qualification(c)
            if ok:
                ranked.append((self.efficiency(c), c))
        ranked.sort(key=lambda t: (-t[0], t[1].scope_id, t[1].ad_id))
        remaining = budget
        scope_used: dict[str, float] = {}
        allocs = []
        for eff, c in ranked:
            if remaining <= 1e-9:
                break
            room = self.scope_cap(c.scope_id) - scope_used.get(c.scope_id, 0.0)
            amt = min(remaining, room, self.ad_cap(c.ad_id, c.scope_id))
            amt = math.floor(amt * 100 + 1e-6) / 100
            if amt <= 0:
                continue
            allocs.append({"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": _num(amt)})
            scope_used[c.scope_id] = scope_used.get(c.scope_id, 0.0) + amt
            remaining -= amt
        return {"allocations": allocs, "unallocated_budget_usd": _num(round(self.budget - sum(a["allocation_usd"] for a in allocs), 2)),
                "rules_applied": self.rules}

    def _single_reservation(self, budget: float) -> dict:
        """Full-budget alternatives: project whole outcomes = floor(price x outcomes/spend), net = outcomes x unit value - price; fund the best positive one."""
        best, table = None, []
        for c in self.cells.values():
            ok, why = self.qualification(c)
            if not ok or not c.spend:
                continue
            price = min(budget, self.scope_cap(c.scope_id), self.ad_cap(c.ad_id, c.scope_id))
            proj = math.floor(price * (c.outcomes or 0) / c.spend + 1e-9)
            if self.objective == "net_value":
                score = proj * self.unit_net_value(c.ad_id) - price
            elif self.objective == "max_confirmed_outcomes":
                score = proj
            else:
                score = -(price / proj) if proj else float("-inf")
            table.append({"ad_id": c.ad_id, "scope_id": c.scope_id, "price_usd": _num(price), "projected_outcomes": proj, "score": _r(score)})
            if (self.objective != "net_value" or score > 0) and (best is None or score > best[0]):
                best = (score, c, price)
        allocs = []
        if best:
            allocs = [{"ad_variant_id": best[1].ad_id, "scope": {"scope_id": best[1].scope_id}, "allocation_usd": _num(best[2])}]
        return {"allocations": allocs, "unallocated_budget_usd": _num(round(self.budget - sum(a["allocation_usd"] for a in allocs), 2)),
                "rules_applied": self.rules, "alternatives": table}

    # ------------------------------------------------------------------ summaries for tools / prompts
    def cell_table(self) -> list[dict]:
        rows = []
        for (ad, sid), c in sorted(self.cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            ok, why = self.qualification(c)
            lim = self.limits.get((ad, sid))
            rows.append({
                "ad_id": ad, "scope_id": sid,
                "delivery_ids": [d["delivery_id"] for d in c.deliveries],
                "spend_usd": _r(c.spend), "qualifying_outcomes": c.outcomes,
                "outcome_status": c.outcome_status, "outcome_report_ids": c.outcome_refs,
                "outcome_note": c.outcome_note or None,
                "other_funnel_counts": c.funnel or None,
                "primary": self.primary(c), "secondary": self.secondary(c),
                "secondary_report_ids": c.sec_refs, "secondary_note": c.sec_note or None,
                "ad_limit": ({"limit_id": lim["limit_id"], "max_spend_usd": lim["max_spend_usd"],
                              "remaining_capacity": lim["remaining_capacity"], "reason": lim["reason"]} if lim else None),
                "fundable": ok, "fundable_reason": why,
            })
        return rows


RULE_KEYS = {"min_confirmed_outcomes", "unit_value_usd", "unit_value_usd_by_ad", "incentive_per_outcome_usd",
             "single_full_budget_reservation", "excluded_scope_ids", "excluded_ad_ids", "budget_override_usd"}


def normalize_rules(rules: dict | None) -> dict:
    """Keep only known, well-typed request rules (extracted from the question text by the model)."""
    out: dict = {"excluded_scope_ids": [], "excluded_ad_ids": []}
    if not isinstance(rules, dict):
        return out
    def num(v):
        try:
            return None if v is None or v == "" else float(v)
        except (TypeError, ValueError):
            return None
    if num(rules.get("min_confirmed_outcomes")):
        out["min_confirmed_outcomes"] = int(num(rules["min_confirmed_outcomes"]))
    for k in ("unit_value_usd", "incentive_per_outcome_usd", "budget_override_usd"):
        if num(rules.get(k)) is not None:
            out[k] = num(rules[k])
    if isinstance(rules.get("unit_value_usd_by_ad"), dict):
        by = {str(k): num(v) for k, v in rules["unit_value_usd_by_ad"].items() if num(v) is not None}
        if by:
            out["unit_value_usd_by_ad"] = by
    for k in ("test_cost_per_arm_usd", "test_fees_usd", "test_delivery_days", "test_reporting_days"):
        if num(rules.get(k)) is not None:
            out[k] = num(rules[k])
    if num(rules.get("test_arms")):
        out["test_arms"] = int(num(rules["test_arms"]))
    if isinstance(rules.get("test_result_needed_by"), str) and len(rules["test_result_needed_by"]) >= 10:
        out["test_result_needed_by"] = rules["test_result_needed_by"][:10]
    if rules.get("single_full_budget_reservation") in (True, "true", "yes", 1):
        out["single_full_budget_reservation"] = True
    for k in ("excluded_scope_ids", "excluded_ad_ids"):
        if isinstance(rules.get(k), list):
            out[k] = [str(x) for x in rules[k]]
    return out


def _num(x):
    if x is None:
        return None
    f = float(x)
    return int(f) if f.is_integer() else round(f, 2)
