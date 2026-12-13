# Token usage and cost report

Source: `usage.jsonl` (978 call records) for the full run of **500 requests** that produced the submitted `output.csv` (agent planning, creative vision descriptions and repair rounds; plus LLM-judge calls if the evaluator was run with --judge).

| Provider | Model | Successful calls | Failed/retried calls | Input tokens | Output tokens | Total tokens | List price in/out per 1M | Est. cost (list) | Billed |
|---|---|---|---|---|---|---|---|---|---|
| gemini | gemini-2.5-flash | 431 | 5 | 2,813,908 | 266,270 | 3,080,178 | $0.3 / $2.5 | $1.5098 | $0.0000 (free tier) |
| gemini | gemini-3.1-flash-lite | 385 | 3 | 2,421,355 | 260,634 | 2,681,989 | n/a (no list price configured) | n/a | $0.0000 (free tier) |
| gemini | gemini-3.5-flash | 0 | 4 | 0 | 0 | 0 | n/a (no list price configured) | n/a | $0.0000 (free tier) |
| gemini | gemini-3.5-flash-lite | 0 | 6 | 0 | 0 | 0 | n/a (no list price configured) | n/a | $0.0000 (free tier) |
| gemini | gemini-3.6-flash | 1 | 4 | 6,179 | 224 | 6,403 | n/a (no list price configured) | n/a | $0.0000 (free tier) |
| gemini | gemini-3.7-flash | 0 | 4 | 0 | 0 | 0 | n/a (no list price configured) | n/a | $0.0000 (free tier) |
| gemini | gemini-3.8-flash | 0 | 2 | 0 | 0 | 0 | n/a (no list price configured) | n/a | $0.0000 (free tier) |
| openrouter | nvidia/nemotron-3-ultra-550b-a55b:free | 50 | 5 | 406,272 | 65,363 | 471,635 | n/a (no list price configured) | n/a | $0.0000 (free tier) |
| organizer | openai/gpt-oss-20b | 56 | 22 | 315,844 | 73,404 | 389,248 | n/a (no list price configured) | n/a | $0.0000 (free tier) |

## Totals

- Model calls: **923** (1.85 per request)
- Input tokens: **5,963,558** · output tokens: **665,895** · total: **6,629,453**
- Average tokens per request: **13,259** (input 11,927, output 1,332)
- Estimated cost at list prices (models with a configured list price only): **$1.5098** total, **$0.00302** per request
- Actually billed: **$0.0000** total, **$0.00000** per request

## Calls by purpose

- gemini/gemini-2.5-flash: agent 424, repair 7
- gemini/gemini-3.1-flash-lite: agent 315, repair 30, vision 40
- gemini/gemini-3.6-flash: agent 1
- openrouter/nvidia/nemotron-3-ultra-550b-a55b:free: agent 50
- organizer/openai/gpt-oss-20b: agent 55, repair 1

Notes: output tokens include model reasoning/thinking tokens where the provider reports them. Creative descriptions are cached per media file, so vision calls are made once per asset, not per request. Prices are list prices per 1M tokens from `code/agent/llm.py` (PRICES); a free tier is billed at $0. Rows with 0 successful calls are daily-quota probes: the agent tried the model, got a free-tier quota error and rotated to the next model in its chain.
