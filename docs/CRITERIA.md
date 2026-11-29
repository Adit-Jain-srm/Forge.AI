# Assignment criteria — status & evidence

Last verified: 2026-11-29 (local Ollama `qwen2.5:3b` + `nomic-embed-text`).

## Core (mandatory) — all met

| # | Requirement | Evidence |
|---|-------------|----------|
| 1 | Intake ≤5 Qs → requirements | `forgeai forge` + `demos/*/artifacts/requirements.json` |
| 2 | Groundability guard | Gaps logged; lexical/dense override for false “unsupported” |
| 3 | Agent + tools only as needed | HR `tools: []`; ship `csv_lookup`, `calculator`; registry: CSV, calculator, Open-Meteo (`weather`), `current_date` |
| 4 | Eval ≥20 answerable/OOS/edge; prompts committed | HR 24 / ship 30 cases; `src/forgeai/prompts/eval_*.md`; template fill when LLM JSON fails |
| 5 | Judge + bias defenses | Deterministic first + order-swap LLM facts; `judge_self_test.json` |
| 6 | Critic–optimizer ≤3 | `iteration_logs.json`, `results.tsv`, `scorecards.json` |
| 7 | Honest report | HR **75%** / ship **60%** overall — remaining failures listed |
| 8 | Runnable product | `forgeai chat` / `ask` / `ui` |
| 9 | Two demos + synthesis prompts | `demos/hr_policy`, `demos/ship_spares` |

## Stretch — all implemented

| Stretch | Evidence |
|---------|----------|
| Prompt tournament | `tournament.json` (3 styles) |
| Budget / early stop | `budget.py` + report stop reason |
| Human checkpoint | `forgeai forge --review` |
| Factory vs human | `demos/baseline_human/` (both **75%** on factory evals) |
| Regression | `forgeai regress` + offline test |
| UI + free hosting | Streamlit `forgeai ui` + `Dockerfile` |

## Prove-it commands

```bash
pytest                                          # 31 passed
forgeai ask "How many paid sick days…" --run demos/hr_policy/artifacts
forgeai ask "What is unit price of SP-1001?" --run demos/ship_spares/artifacts
```
