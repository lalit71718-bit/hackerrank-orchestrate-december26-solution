# Campaign budget agent — "Are the Campaigns Working?"

An LLM agent that decides, for each marketing request, which ad variants to fund, in which scopes and how much,
plus creative recommendations, completed-test findings or proposed A/B tests, evidence citations and a rationale.
A deterministic evidence layer and verifier keep every number and every dollar honest; an evaluator audits the
full run from retrieval to decision.

## Results of the submitted run

| | |
|---|---|
| Requests answered | 500 / 500 (`output.csv` at the repository root) |
| Evaluator verdicts | **498 pass**, 2 minor issues (`case_93`, `case_388`), 0 fail — see [`evaluation/evaluation.md`](evaluation/evaluation.md) |
| Answered by | a model in every case (no deterministic fallback): gemini-3.1-flash-lite 282, gemini-2.5-flash 176, gpt-oss-20b (Groq) 28, nemotron-3-ultra (OpenRouter) 12, gemini-3.8-flash 2 |
| Tokens | ~6.6 M total, all on free tiers ($0 billed) — see [`evaluation/usage_report.md`](evaluation/usage_report.md) |
| Reproducibility | `python code/main.py --no-llm` rebuilds a byte-identical `output.csv` from the saved traces in `code/traces/` |

`case_93` is flagged only because it differs from the deterministic reference: the signed handoff clears only the
dark device hero, and the model correctly funded that creative instead of the reference's cheaper silver render.

## Architecture

```
request row ──► ToolBox (read-only tools, all filtered by as_of) ──► PlannerAgent (LLM tool loop)
                 │  get_campaign_brief   list_scopes          │         │ JSON plan + request_rules
                 │  query_performance    get_ab_tests         │         ▼
                 │  get_video_segments   inspect_creative ◄── vision model (cached per media file, OpenCV frames)
                 │  get_peer_ads         plan_test_feasibility│   Verifier (validate.py): eligibility, scope caps,
                 │  calculate            get_reference_allocation  ad limits, budget, cutoff status, secondary limit,
                 ▼                                                comparison IDs, citations published by as_of
            metrics.py: per (ad, scope) cell — spend, qualifying      │ problems? ─► one repair round with findings
            outcomes, primary metric, secondary rate, status          ▼
            (confirmed / pending / unavailable), caps, reference   output row ──► output.csv  + trace JSON per case
            allocation (greedy fill by efficiency under all caps)
```

* `agent/data.py` — loads the SQLite tables, briefs and media index.
* `agent/metrics.py` — the deterministic evidence layer. For each (ad, scope) it takes the latest report
  published by `as_of`, marks pending/unavailable results, pools deliveries, computes cost per outcome /
  net value per $ / confirmed outcomes, the secondary rate with numerator/denominator, the limit check,
  margin and "one more event" sensitivity, and builds a reference allocation. It reproduces **37/37** of
  the worked sample allocations.
* `agent/tools.py` — the agent's tools (JSON Schema specs + implementations). Every call is logged with
  the source IDs it returned, so the evaluator can audit retrieval.
* `agent/llm.py` — one interface, three interchangeable providers (Gemini, organizer/OpenAI-compatible,
  Anthropic) with rate limiting, retries and token metering.
* `agent/planner.py` — the agent: prefetch core tools → tool loop (the model may inspect creatives, peer
  ads, test feasibility, arithmetic) → JSON plan → verifier → one repair round → output row.
* `agent/prompts.py` — system prompt, repair prompt, creative-description prompt, judge prompt.
* `evaluation/main.py` — the evaluator; `evaluation/usage_report.py` — token/cost report.

### Where the LLM decides vs. where code verifies

The model reads the question, decides what evidence matters, inspects creatives, interprets completed tests
(what changed, what was held fixed, whether an element can be credited), designs follow-up tests, writes the
creative brief and rationale, and **extracts request-specific rules** from the text (e.g. "require at least 10
confirmed outcomes", signed per-ad contribution terms that sit in an ad-limit note, "reservations are
full-budget alternatives", a closed market). Code then applies those rules exactly: the verifier recomputes the
reference allocation with the model's `request_rules`, rejects ineligible/over-cap/limit-failing spend, and
fills `decision_metrics_json` with recomputed values. Hard violations trigger one repair round; if the plan is
still invalid (or no model is available) the verified allocation is used and the trace says why.

### How comparisons are used

`get_ab_tests` returns each completed comparison visible at the cutoff with its design text (changed element,
held-fixed list, assignment) and per-arm spend, outcomes, cost per outcome and secondary rate (pooled when an arm
has several deliveries). The model reports both arms, which met the limit and whether the test isolates a
single element (only then is that element credited). When more evidence would change the decision it proposes a
test (arms, varied, held_fixed, decision_rule) and, when the request prices it, calls `plan_test_feasibility`
for `estimated_cost_usd`, `available_for_test_usd` (budget − rollout allocations) and `fits_budget` /
`fits_deadline`. Video segment metrics (retention and CTA clicks per 100 playbacks by timestamp window) suggest
which shot to test; qualifying outcomes decide what is funded.

## Setup

```bash
pip install -r code/requirements.txt
cp code/.env.example code/.env      # then fill in ONE provider key (never commit it)
```

Provider choice (`LLM_PROVIDER` in `code/.env` or the environment):

| Provider | Key / settings | Default model |
|---|---|---|
| `gemini` (free tier works) | `GEMINI_API_KEY`, optional `LLM_RPM` (default 9) | `gemini-2.5-flash` |
| `organizer` (any OpenAI-compatible endpoint, e.g. Groq) | `ORGANIZER_API_KEY`, `ORGANIZER_BASE_URL` | `grok-4.7` |
| `openrouter` | `OPENROUTER_API_KEY`, optional `OPENROUTER_BASE_URL` | `deepseek/deepseek-chat:free` |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |

Override the model with `LLM_MODEL`; the judge uses `JUDGE_PROVIDER` / `JUDGE_MODEL` (defaults to the agent's).

## Run

From the repository root:

```bash
# 1. sample run + evaluation against the worked plans
python code/main.py --requests dataset/sample_marketing_requests.csv --out code/runs/sample/output.csv --traces code/runs/sample/traces
python code/evaluation/main.py --requests dataset/sample_marketing_requests.csv --output code/runs/sample/output.csv \
       --traces code/runs/sample/traces --gold dataset/sample_output.csv --md code/runs/sample/evaluation.md --judge

# 2. full scored run -> output.csv at the repo root, traces in code/traces (resumable)
python code/main.py
python code/evaluation/main.py --judge            # -> code/evaluation/evaluation.md (one verdict per case)
python code/evaluation/usage_report.py            # -> code/evaluation/usage_report.md

# no API key? deterministic verified plans only (no creative/test reasoning)
python code/main.py --no-llm
```

The run is resumable: cases with an existing trace are skipped (`--force` to redo, `--cases case_1,case_2` to
select). If a free-tier daily quota runs out, the affected cases fall back to the verified deterministic plan and
are flagged in their trace; delete those traces and re-run later.

## How the submitted run was produced (free tiers only)

The submitted `output.csv` was generated with free API tiers, so the run was organised around daily quotas:

* **Gemini** (`LLM_PROVIDER=gemini`) with a model chain
  `GEMINI_MODEL=gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash,gemini-2.5-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite`.
  When a model returns a daily-quota error the agent rotates to the next model automatically (see `agent/llm.py`).
  In the final run most cases were answered by `gemini-2.5-flash` and `gemini-3.1-flash-lite`; each trace records
  `model_used`. Creative descriptions use `VISION_MODEL` (flash-lite chain) and are cached per media file.
* **Groq** (`LLM_PROVIDER=organizer`, `ORGANIZER_BASE_URL=https://api.groq.com/openai/v1`,
  `ORGANIZER_MODEL=openai/gpt-oss-20b`) ran in parallel on the easiest requests until its free daily token allowance ran out.
* Both processes share `code/traces/`: a lock file claims each case, `--priority` / `--easy-first` order the work,
  `--stop-on-quota` leaves unsolved cases for a later run instead of writing a weaker plan, and `--skip-failed` keeps a
  failed model attempt from replacing an existing trace.
* Cases whose evaluator verdict was not `pass` (and all "book at most one block" requests) were re-run with
  `--cases ... --force --skip-failed` after prompt fixes. `python code/main.py --no-llm` with every trace present simply
  rebuilds `output.csv` from the saved traces (it never runs the fallback for a case that already has a trace).

Commands used:

```bash
python code/main.py --priority --stop-on-quota --workers 2                        # Gemini chain
LLM_PROVIDER=organizer AGENT_MAX_TURNS=2 python code/main.py --easy-first --stop-on-quota --skip-failed --workers 1 \
      --out code/runs/groq_output.csv                                             # Groq, same traces dir
python code/main.py --cases <ids> --force --skip-failed --stop-on-quota          # targeted re-runs
python code/main.py --no-llm                                                      # rebuild output.csv from traces
python code/evaluation/main.py                                                    # evaluation/evaluation.md
python code/evaluation/usage_report.py --free-tier gemini,organizer               # evaluation/usage_report.md
```

## Evaluation

`evaluation/main.py` gives one verdict per case (pass / minor_issues / fail):

* **Evidence** — required retrieval tools were called; cited IDs exist and were published by `as_of`; the
  outcome, secondary, scope and ad-limit records behind each funded cell are cited.
* **Reasoning** — decision metrics recompute from the records; analyzed comparisons use real tests visible
  at the cutoff; proposed tests have varied / held-fixed / decision rule; priced tests include cost,
  available budget (= budget − rollout) and fit; timestamp asks cite a timestamp.
* **Decision** — eligible scopes and fundable cells only; caps, ad limits and budget respected; secondary limit
  holds for every funded cell; unallocated budget reconciles; agreement with the verified reference.
* Optional **LLM judge** (`--judge`) scores evidence / reasoning / decision 1–5 with a short verdict.
* With `--gold`, agreement with the worked sample plans (allocations, unallocated, evidence recall, comparison
  types, creative presence).

## Nondeterminism and reproducibility

* Which model answered a case depends on remaining free quota at run time (recorded as `model_used` in each trace), so
  a re-run can route a case to a different model. Allocations are verified deterministically either way.
* Temperature is 0.2 (Gemini/OpenAI); Claude uses adaptive thinking. Wording of rationales, creative ideas and
  test designs can vary between runs; allocations are stabilised by the verifier.
* Creative descriptions are cached in `code/cache/creative_descriptions.json` (shipped), so re-runs reuse them.
* Every case's full trace (tool calls, model turns, verification, final row) is in `code/traces/`, and
  every model call's tokens are in `code/traces/usage.jsonl`.

## Packaging

`python code/package.py` writes `code.zip` from `code/` (excludes `.env`, `__pycache__`, `runs/`).
