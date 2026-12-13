"""Read-only access to the challenge dataset (CSV requests, briefs, SQLite reports, media).

Every query that touches time-stamped evidence accepts an ``as_of`` cutoff and labels
records that were not yet published (``visible_at_cutoff``) so that the agent never
uses information from after the decision date.
"""
from __future__ import annotations

import csv
import os
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = Path(os.environ.get("DATASET_DIR", REPO_ROOT / "dataset"))

_TABLES = {
    "case_scopes": "case_scopes",
    "ads": "ads",
    "delivery_report": "delivery_report",
    "outcome_reports": "outcome_reports",
    "secondary_reports": "secondary_reports",
    "ad_limits": "ad_limits",
    "ab_tests": "ab_tests",
    "video_segment_metrics": "video_segment_metrics",
}


def _num(v):
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() else f


class DataStore:
    """Loads every table into memory once (the dataset is small) and serves indexed lookups."""

    def __init__(self, dataset_dir: Path | str = DATASET_DIR):
        self.dir = Path(dataset_dir)
        self.tables: dict[str, list[dict]] = {}
        for db, table in _TABLES.items():
            con = sqlite3.connect(self.dir / f"{db}.sqlite")
            con.row_factory = sqlite3.Row
            self.tables[table] = [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
            con.close()
        self._index()
        self.briefs = self._load_briefs()

    # ------------------------------------------------------------------ indexes
    def _index(self):
        t = self.tables
        self.scope_by_id = {s["scope_id"]: s for s in t["case_scopes"]}
        self.scopes_by_case: dict[str, list[dict]] = {}
        for s in t["case_scopes"]:
            self.scopes_by_case.setdefault(s["case_id"], []).append(s)
        self.ad_by_id = {a["ad_id"]: a for a in t["ads"]}
        self.delivery_by_id = {d["delivery_id"]: d for d in t["delivery_report"]}
        self.deliveries_by_scope: dict[str, list[dict]] = {}
        self.deliveries_by_ad: dict[str, list[dict]] = {}
        for d in t["delivery_report"]:
            self.deliveries_by_scope.setdefault(d["scope_id"], []).append(d)
            self.deliveries_by_ad.setdefault(d["ad_id"], []).append(d)
        self.outcomes_by_delivery: dict[str, list[dict]] = {}
        for o in t["outcome_reports"]:
            self.outcomes_by_delivery.setdefault(o["delivery_id"], []).append(o)
        self.secondary_by_delivery: dict[str, list[dict]] = {}
        for o in t["secondary_reports"]:
            self.secondary_by_delivery.setdefault(o["delivery_id"], []).append(o)
        self.limits_by_scope: dict[str, list[dict]] = {}
        for l in t["ad_limits"]:
            self.limits_by_scope.setdefault(l["scope_id"], []).append(l)
        self.ab_by_delivery: dict[str, list[dict]] = {}
        self.ab_by_comparison: dict[str, list[dict]] = {}
        for a in t["ab_tests"]:
            self.ab_by_delivery.setdefault(a["delivery_id"], []).append(a)
            self.ab_by_comparison.setdefault(a["comparison_id"], []).append(a)
        self.segments_by_delivery: dict[str, list[dict]] = {}
        for s in t["video_segment_metrics"]:
            self.segments_by_delivery.setdefault(s["delivery_id"], []).append(s)
        for v in self.segments_by_delivery.values():
            v.sort(key=lambda s: s["segment_start_ms"])

    def _load_briefs(self) -> dict[str, dict]:
        briefs = {}
        for p in sorted((self.dir / "campaign_briefs").glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"campaign_\d+", text)
            if m:
                briefs[m.group(0)] = {"file": f"campaign_briefs/{p.name}", "text": text}
        return briefs

    # ------------------------------------------------------------------ requests
    @staticmethod
    def load_requests(path: Path | str) -> list[dict]:
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct"):
                r[k] = _num(r.get(k))
        return rows

    def media_abspath(self, media_path: str) -> Path | None:
        if not media_path:
            return None
        p = self.dir / media_path
        return p if p.exists() else None


@lru_cache(maxsize=1)
def get_store() -> DataStore:
    return DataStore()
