# Factory vs human baseline (HR)

Same documents (`demos/hr_policy/documents`) and the **factory-generated** eval set
(`demos/hr_policy/artifacts/eval_set.json`).

| Agent | Source | Overall pass | Holdout | Dev | Failures |
|-------|--------|--------------|---------|-----|----------|
| Factory `i_need_an_assistant_…` | `demos/hr_policy/artifacts` | **75%** (CRAG +0.50) | 50% | 88% | 6 prompt_defect |
| Human hand-written | `demos/baseline_human/hr_agent_definition.json` | **75%** (CRAG +0.50) | 50% | 88% | 6 prompt_defect |

## Where the factory wins

- Produces requirements, eval set, tournament, optimizer logs, and an honest report **unattended**.
- Tool discipline is automatic (HR correctly gets **no** tools).
- Groundability + refuse-list wiring is generated, not hand-maintained.

## Where the human wins (or ties)

- On this run the hand-written prompt matched factory overall score (75%). Cross-doc “relate” questions remain hard for both under the small local model + extractive fallback.
- A careful human can still craft clearer persona wording (factory name slug is still LLM/heuristic-noisy when JSON fails).

## How to reproduce

```bash
forgeai evaluate \
  --agent demos/baseline_human/hr_agent_definition.json \
  --docs demos/hr_policy/documents \
  --evals demos/hr_policy/artifacts/eval_set.json \
  --out demos/baseline_human/artifacts/scorecard.json
```
