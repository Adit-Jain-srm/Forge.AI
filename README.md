# ForgeAI

**The agent that builds agents.**

ForgeAI takes a one-paragraph brief plus a folder of documents and autonomously produces a working, tested agent: system prompt, retrieval config, tool selection, output contract, and an auto-generated evaluation set — then improves itself until evals pass or the iteration budget runs out.

This is **not** another AutoRAG. AutoRAG optimizes an existing RAG pipeline. ForgeAI is a **compiler**: brief → requirements → agent definition → evals → critic loop → deployable agent + honest report.

## Free stack (no paid APIs)

| Piece | Choice |
|-------|--------|
| LLM | Ollama (`qwen2.5:3b` default) |
| Embeddings | Ollama (`nomic-embed-text`) |
| Vector store | In-process cosine over NumPy |
| Tools | CSV lookup, calculator, Open-Meteo, current date |
| CLI | Typer + Rich |
| UI | Streamlit (`forgeai ui`) |

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
pip install -e ".[ui,dev]"
```

## Quick start

```bash
# Run the factory (interactive intake, ≤5 clarifying questions)
forgeai forge \
  --brief-file demos/hr_policy/brief.txt \
  --docs demos/hr_policy/documents \
  --out demos/hr_policy/artifacts

# Non-interactive (for demos / CI / review day) — uses interviewer default answers
forgeai forge -y \
  --brief-file demos/hr_policy/brief.txt \
  --docs demos/hr_policy/documents \
  --out demos/hr_policy/artifacts

# Chat with the produced agent
forgeai chat --run demos/hr_policy/artifacts

# One-shot ask / Streamlit UI / regression after doc changes
forgeai ask "How many paid sick days do staff get?" --run demos/hr_policy/artifacts
forgeai ui
forgeai regress --run demos/hr_policy/artifacts --docs demos/hr_policy/documents_v2 --out demos/hr_policy/regress
```

## Core pipeline (maps to assignment requirements)

1. **Intake interviewer** — brief + doc inventory → ≤5 questions → `requirements.json`
2. **Groundability guard** — flags unsupported / live-data topics before generation
3. **Agent generator** — declarative definition (prompt, retrieval, tools, output contract) + prompt tournament
4. **Eval generator** — ≥20 cases from the documents (answerable / out-of-scope / edge) with verbatim excerpt gates, dedupe, and stratified dev/holdout
5. **Judge** — deterministic checks + span-recall failure classification + bias-defended LLM-as-judge + CRAG score
6. **Critic–optimizer** — classify failures → keep/discard patches → `results.tsv` (max 3 iterations, budget early-stop)
7. **Honest reporting** — scorecards, iteration logs, remaining failures, judge self-test
8. **Runnable product** — `forgeai chat` / `forgeai ask` / `forgeai ui`
9. **Two demos** — `demos/hr_policy` and `demos/ship_spares` with full artifacts

Generation prompts are committed under `src/forgeai/prompts/`. Offline tests use a deterministic FakeBackend so the whole factory runs without Ollama (`pytest`).

## Tool registry discipline

The factory may only attach tools the brief needs. An HR agent that receives `open_meteo` is treated as a factory defect (hard filter + generator instructions).

## Research adaptations (not forks)

Patterns were studied from public research repos under `research/` and adapted into ForgeAI. See `docs/research-notes.md` and `THIRD_PARTY_NOTICES.md`.

| Source | What we adapted |
|--------|-----------------|
| autoRAG | Chunk strategies, CRAG scoring, keep/discard + `results.tsv` |
| AutoRetrieval | Verbatim excerpt locate, span recall, question–excerpt similarity / dedupe |
| multi-agent-codegen | Token/latency budget tracker and early stop |
| Agentic-Rag / openagent | Runtime stage ideas (retrieve → generate → validate) |

## Differentiation vs closest OSS

| | AutoRAG | AutoRetrieval | ForgeAI |
|--|---------|---------------|---------|
| Starts from | Existing RAG config | Document corpus | Business brief |
| Compiles agent | No | No | Yes |
| Tool selection | Partial | No | Yes (registry) |
| Output contract | No | No | Yes |
| Returns | Experiment metrics | Retrieval metrics | Deployable agent + report |

## Stretch goals (implemented)

| Stretch | How |
|---------|-----|
| Prompt tournament | 3 styles → `tournament.json` + report section |
| Budget enforcement | `BudgetTracker` + early stop when fixes stop paying |
| Human checkpoint | `forgeai forge --review` |
| Factory vs human baseline | `demos/baseline_human/` hand-written agent + eval comparison |
| Regression mode | `forgeai regress --run … --docs …` |
| UI + free hosting | `forgeai ui` (Streamlit) + `Dockerfile` for Spaces/Render |

### Host on a free tier

```bash
# Hugging Face Spaces / Render / any Docker host with Ollama reachable via OLLAMA_HOST
docker build -t forgeai .
docker run -p 8501:8501 -e OLLAMA_HOST=http://host.docker.internal:11434 forgeai
```

Point Spaces at `src/forgeai/ui/app.py` with SDK `docker` or Streamlit, and set `OLLAMA_HOST` to a reachable Ollama endpoint.

## Project layout

```
src/forgeai/          # factory + runner
  prompts/            # committed generation prompts
demos/
  hr_policy/          # demo A (HR policies)
  ship_spares/        # demo B (catalogue CSV + supplier sheets)
  baseline_human/     # hand-written HR agent + comparison artifacts
docs/research-notes.md
tests/                # offline FakeBackend end-to-end suite
Dockerfile            # Streamlit free-tier image
```

## Environment

| Variable | Default | Meaning |
|----------|---------|---------|
| `FORGEAI_LLM_MODEL` | `qwen2.5:3b` | Ollama chat model |
| `FORGEAI_EMBED_MODEL` | `nomic-embed-text` | Ollama embed model |
| `FORGEAI_JUDGE_MODEL` | (same as LLM) | Optional separate judge model |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama endpoint |
| `FORGEAI_BUDGET_TOKENS` | `3000000` | Soft token budget for a forge run |
| `FORGEAI_BUDGET_SECONDS` | `5400` | Soft wall-clock budget |

## License

Assignment submission for OceanAI campus recruitment. Not for redistribution to other candidates.
