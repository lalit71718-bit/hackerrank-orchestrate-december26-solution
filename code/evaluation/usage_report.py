"""Build evaluation/usage_report.md from the usage.jsonl written during the run (agent + vision + judge calls).

  python code/evaluation/usage_report.py --usage code/traces/usage.jsonl --requests 500
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agent.llm import PRICES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usage", default=str(HERE.parent / "traces" / "usage.jsonl"))
    ap.add_argument("--requests", type=int, default=500, help="number of requests in the run")
    ap.add_argument("--out", default=str(HERE / "usage_report.md"))
    ap.add_argument("--free-tier", default="", help="comma-separated providers billed at $0 in this run (e.g. gemini)")
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.usage).read_text(encoding="utf-8").splitlines() if l.strip()]
    free = {p.strip() for p in args.free_tier.split(",") if p.strip()}
    by_model = defaultdict(lambda: {"calls": 0, "failed": 0, "in": 0, "out": 0, "purposes": defaultdict(int)})
    for r in recs:
        k = (r["provider"], r["model"])
        m = by_model[k]
        if r.get("ok", True):
            m["calls"] += 1
            m["in"] += r.get("input_tokens", 0)
            m["out"] += r.get("output_tokens", 0)
            m["purposes"][r.get("purpose", "agent")] += 1
        else:
            m["failed"] += 1
    n = max(1, args.requests)
    lines = ["# Token usage and cost report", "",
             f"Source: `{Path(args.usage).name}` ({len(recs)} call records) for the full run of **{args.requests} requests** "
             "that produced the submitted `output.csv` (agent planning, creative vision descriptions and repair rounds; plus LLM-judge calls if the evaluator was run with --judge).", "",
             "| Provider | Model | Successful calls | Failed/retried calls | Input tokens | Output tokens | Total tokens | List price in/out per 1M | Est. cost (list) | Billed |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    T = {"calls": 0, "in": 0, "out": 0, "cost": 0.0, "billed": 0.0}
    for (prov, model), m in sorted(by_model.items()):
        known = model in PRICES
        pin, pout = PRICES.get(model, (0.0, 0.0))
        cost = m["in"] / 1e6 * pin + m["out"] / 1e6 * pout
        billed = 0.0 if prov in free else cost
        price_txt = f"${pin} / ${pout}" if known else "n/a (no list price configured)"
        cost_txt = f"${cost:,.4f}" if known else "n/a"
        lines.append(f"| {prov} | {model} | {m['calls']} | {m['failed']} | {m['in']:,} | {m['out']:,} | {m['in'] + m['out']:,} | "
                     f"{price_txt} | {cost_txt} | ${billed:,.4f}{' (free tier)' if prov in free else ''} |")
        T["calls"] += m["calls"]; T["in"] += m["in"]; T["out"] += m["out"]; T["cost"] += cost; T["billed"] += billed
    tot = T["in"] + T["out"]
    lines += ["", "## Totals", "",
              f"- Model calls: **{T['calls']:,}** ({T['calls'] / n:.2f} per request)",
              f"- Input tokens: **{T['in']:,}** · output tokens: **{T['out']:,}** · total: **{tot:,}**",
              f"- Average tokens per request: **{tot / n:,.0f}** (input {T['in'] / n:,.0f}, output {T['out'] / n:,.0f})",
              f"- Estimated cost at list prices (models with a configured list price only): **${T['cost']:,.4f}** total, **${T['cost'] / n:,.5f}** per request",
              f"- Actually billed: **${T['billed']:,.4f}** total, **${T['billed'] / n:,.5f}** per request", "",
              "## Calls by purpose", ""]
    for (prov, model), m in sorted(by_model.items()):
        if m["purposes"]:
            lines.append(f"- {prov}/{model}: " + ", ".join(f"{k} {v}" for k, v in sorted(m["purposes"].items())))
    lines += ["", "Notes: output tokens include model reasoning/thinking tokens where the provider reports them. "
              "Creative descriptions are cached per media file, so vision calls are made once per asset, not per request. "
              "Prices are list prices per 1M tokens from `code/agent/llm.py` (PRICES); a free tier is billed at $0. "
              "Rows with 0 successful calls are daily-quota probes: the agent tried the model, got a free-tier quota error and "
              "rotated to the next model in its chain."]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
