# ForgeAI

OceanAI campus recruitment submission — **Jr. GenAI Engineer**.

ForgeAI is a local, unattended factory that turns a one-paragraph brief and a document folder into a **working, tested agent**: system prompt, retrieval config, tool selection, output contract, generated evals, critic–optimizer loop, and an honest quality report.

It is built for review day: an unseen brief and document set, run without hand-tuning, returning a runnable agent plus evidence of what still fails.

## Stack

| Layer | Choice |
|-------|--------|
| LLM / embeddings | Ollama — `qwen2.5:3b`, `nomic-embed-text` |
| Retrieval | Hybrid BM25 + dense (NumPy), RRF fusion |
| Tools | `csv_lookup`, `calculator`, `weather` (Open-Meteo), `current_date` |
| Interface | CLI (`forgeai`) and Streamlit (`forgeai ui`) |
| Runtime | Python ≥ 3.11, free / local only (no paid APIs) |

## Setup

```bash
# 1. Ollama models
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# 2. Install
pip install -e ".[ui,dev]"

# 3. Offline checks (no Ollama required)
pytest
```

Optional environment overrides:

| Variable | Default | Purpose |
|----------|---------|---------|
| `FORGEAI_LLM_MODEL` | `qwen2.5:3b` | Chat / generation model |
| `FORGEAI_EMBED_MODEL` | `nomic-embed-text` | Embeddings |
| `FORGEAI_JUDGE_MODEL` | same as LLM | Optional separate judge |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama endpoint |
| `FORGEAI_BUDGET_TOKENS` | `3000000` | Soft token budget per forge |
| `FORGEAI_BUDGET_SECONDS` | `5400` | Soft wall-clock budget |

## Run the factory

```bash
# Interactive intake (≤5 clarifying questions)
forgeai forge \
  --brief-file demos/hr_policy/brief.txt \
  --docs demos/hr_policy/documents \
  --out demos/hr_policy/artifacts

# Unattended (review day / CI) — interviewer uses default answers
forgeai forge -y \
  --brief-file demos/hr_policy/brief.txt \
  --docs demos/hr_policy/documents \
  --out demos/hr_policy/artifacts

# Human checkpoint before generation
forgeai forge --review \
  --brief-file demos/hr_policy/brief.txt \
  --docs demos/hr_policy/documents \
  --out runs/reviewed

# Resume a partial run
forgeai forge -y --resume \
  --brief-file demos/hr_policy/brief.txt \
  --docs demos/hr_policy/documents \
  --out demos/hr_policy/artifacts
```

Each successful run writes under `--out`:

| Artifact | Contents |
|----------|----------|
| `requirements.json` | Scope, audience, tone, must-answer / must-refuse, groundability |
| `agent_definition.json` | Final agent (prompt, retrieval, tools, contract) |
| `eval_set.json` | Generated cases (≥20), with grounding / refuse labels |
| `eval_generation_log.json` | Accept / reject gates for eval quality |
| `tournament.json` | Prompt-style comparison |
| `scorecards.json` / `iteration_logs.json` / `results.tsv` | Per-iteration metrics and keep/discard decisions |
| `judge_self_test.json` | Known-good / known-bad judge probes |
| `report.md` / `report.json` | Honest summary: pass rates, remaining failures, why |
| `run_manifest.json` | Models, document fingerprints, paths |

Generation prompts are committed in `src/forgeai/prompts/` (not handwritten per demo).

## Chat with a produced agent

```bash
# Interactive
forgeai chat --run demos/hr_policy/artifacts

# One-shot
forgeai ask "How many paid sick days do shore staff receive?" \
  --run demos/hr_policy/artifacts

forgeai ask "What is the unit price of SKU SP-1001?" \
  --run demos/ship_spares/artifacts

# Streamlit: factory + chat + reports
forgeai ui
```

## Demonstrations (committed)

Two deliberately different briefs. Full artifacts are under each `demos/*/artifacts/`. Document synthesis prompts are committed beside each corpus.

### Demo A — HR policy (shore staff)

| | |
|--|--|
| Brief | `demos/hr_policy/brief.txt` |
| Documents | Leave PDF, remote-work TXT, expense/conduct TXT |
| Agent | `shore_staff_hr_assistant` |
| Tools attached | **none** (by design) |
| Eval cases | 24 |
| Results (qwen2.5:3b) | Dev **87.5%**, holdout **50%**, overall **75%** |

```bash
forgeai forge -y \
  --brief-file demos/hr_policy/brief.txt \
  --docs demos/hr_policy/documents \
  --out demos/hr_policy/artifacts

forgeai ask "How many paid sick days do shore staff receive?" \
  --run demos/hr_policy/artifacts
# → cites leave_policy.pdf with the stated sick-day figure
```

### Demo B — Ship spares procurement

| | |
|--|--|
| Brief | `demos/ship_spares/brief.txt` |
| Documents | Catalogue CSV + supplier PDF/TXT |
| Agent | `ship_spares_assistant` |
| Tools attached | `csv_lookup`, `calculator` |
| Eval cases | 30 |
| Results (qwen2.5:3b) | Dev **60%**, holdout **60%**, overall **60%** |

```bash
forgeai forge -y \
  --brief-file demos/ship_spares/brief.txt \
  --docs demos/ship_spares/documents \
  --out demos/ship_spares/artifacts

forgeai ask "What is the unit price of SKU SP-1001?" \
  --run demos/ship_spares/artifacts
# → uses catalogue lookup; unit_price_usd 420.00
```

### Factory vs human baseline (stretch)

Hand-written HR agent evaluated on the **factory** eval set:

```bash
forgeai evaluate \
  --agent demos/baseline_human/hr_agent_definition.json \
  --docs demos/hr_policy/documents \
  --evals demos/hr_policy/artifacts/eval_set.json \
  --out demos/baseline_human/artifacts/scorecard.json
```

Both factory and human scored **75%** overall on that set. Write-up: `demos/baseline_human/comparison.md`.

### Regression after document change (stretch)

```bash
forgeai regress \
  --run demos/hr_policy/artifacts \
  --docs path/to/updated_documents \
  --out demos/hr_policy/regress
```

## Pipeline (assignment mapping)

| # | Requirement | Implementation |
|---|-------------|----------------|
| 1 | Intake interviewer | ≤5 CLI questions → `requirements.json` |
| 2 | Groundability guard | Unsupported / live-data topics flagged before generation |
| 3 | Agent generator | Prompt, chunking/retrieval, tools from registry, output contract |
| 4 | Eval generator | ≥20 cases: answerable (grounded), out-of-scope, edge; prompts in repo |
| 5 | Judge | Deterministic checks + span recall + bias-defended LLM judge + CRAG |
| 6 | Critic–optimizer | Classify failures → targeted fix → re-run; max 3; logged keep/discard |
| 7 | Honest reporting | Scorecards + remaining failures (not a forced 100%) |
| 8 | Runnable product | `forgeai chat` / `ask` / `ui` |
| 9 | Two demos | `demos/hr_policy`, `demos/ship_spares` with full artifacts |

**Tool discipline:** the factory attaches only tools justified by the brief and corpus. An HR agent with weather attached is treated as a factory defect.

**Stretch (implemented):** prompt tournament, token/latency budget with early stop, `--review` checkpoint, factory-vs-human baseline, regression mode, Streamlit UI + `Dockerfile`.

Evidence checklist: `docs/CRITERIA.md`.

## Layout

```
src/forgeai/           factory, runtime, tools, prompts, Streamlit UI
tests/                 offline FakeBackend end-to-end suite
demos/hr_policy/       brief, documents, synthesis prompts, artifacts
demos/ship_spares/     brief, documents, synthesis prompts, artifacts
demos/baseline_human/  hand-written agent + comparison
docs/                  CRITERIA.md, research-notes.md
Dockerfile             Streamlit image for free-tier hosts
```

## Hosting (optional)

```bash
docker build -t forgeai .
docker run -p 8501:8501 -e OLLAMA_HOST=http://host.docker.internal:11434 forgeai
```

Point Hugging Face Spaces / Render / Streamlit Community Cloud at `src/forgeai/ui/app.py` with a reachable `OLLAMA_HOST`.

## Research notes

Patterns from public research (AutoRAG, AutoRetrieval, multi-agent-codegen, and related RAG runtimes) were adapted into ForgeAI — not forked wholesale. Details: `docs/research-notes.md`, `THIRD_PARTY_NOTICES.md`.

## License

Assignment submission for OceanAI campus recruitment. Do not redistribute to other candidates.
