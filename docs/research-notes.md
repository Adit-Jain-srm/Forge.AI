# Research notes: what existing projects do, and what ForgeAI takes from them

ForgeAI sits on top of three ideas that already exist separately. None of the projects below
goes from a one-paragraph brief to a tested, deployable agent definition.

## autoRAG (SamSpectre) — optimizer for a fixed RAG pipeline

- Fixed infrastructure (`rag.py`, `pipeline.py`, `evaluate.py`) is separated from the mutable
  surface (`config.yaml`, skill prompts). The optimizer is only allowed to touch the mutable surface.
  **ForgeAI copy:** the agent definition is the only mutable surface; runtime, judge and eval set are frozen
  during optimization.
- One change per experiment, keep if the score improves, otherwise discard, log to `results.tsv`.
  **ForgeAI copy:** same protocol, with decisions made on the dev split only.
- CRAG score = accuracy - hallucination rate. A wrong answer costs -1, "I don't know" costs 0.
  **ForgeAI copy:** reported next to pass rate so a refusal-happy agent and a hallucinating agent
  are distinguishable.
- Answer validator stage that rejects unsupported answers. **ForgeAI copy:** optional pipeline stage
  the optimizer can switch on when hallucinations dominate.
- Insight from its experiment log: prompt calibration beat model upgrades; hallucination control was
  the main lever. This shaped the fix ordering (cheap prompt/retrieval changes first).

## autoretrieval (daly2211) — document-derived eval sets

- Generates questions from a corpus window and asks for verbatim references, then locates them in
  the corpus (`rigorous_document_search`: exact, whitespace-insensitive, then fuzzy >= 98).
  **ForgeAI copy:** every answerable eval case must carry an excerpt that is found in the source document.
  When the small local LLM fails JSON generation, ForgeAI falls back to **template fills from the same
  corpus windows** (still verbatim-span grounded) so the factory never ships a dishonest empty eval set.
- Filters references whose embedding similarity to the question is too low, and removes near-duplicate
  questions. **ForgeAI copy:** both filters, plus a new one — out-of-scope questions are rejected if
  they are near-duplicates of answerable ones (this is the exact bug that broke ForgeAI v1's ship-spares eval).
- Scores retrieval by character-range overlap between retrieved chunks and the reference excerpt.
  **ForgeAI copy:** span recall is used by the judge to tell a *retrieval miss* from a *prompt defect*.

## multi-agent-codegen (tathadn) — requirement to tested code

- LangGraph flow: planner -> coder -> reviewer -> tester, conditional edge back to coder, iteration cap.
- Budget tracker that raises once spend crosses a limit.
  **ForgeAI copy:** token/latency budget (free local models have no dollar cost), checked before each
  optimizer iteration, with early stop when an iteration no longer pays for itself.

## Agentic-Rag (Laib00) — runtime behavior reference

- Dense + BM25 fused with RRF, then cross-encoder rerank, self-correction, web fallback.
- No license, so ForgeAI re-implements hybrid retrieval from scratch (BM25 + RRF are standard techniques).
  Reranking is skipped to stay within a 4 GB GPU and keep the stack free.

## OpenAgent / ai-agent-playground

- Platform references (tool registry, provider abstraction, evaluation gates). Not reused directly.

## ForgeAI's differentiating layer

| Concern | Existing projects | ForgeAI |
|---------|-------------------|---------|
| Starting point | an existing pipeline or benchmark | a one-paragraph brief + unseen documents |
| Requirements | none | interviewed, structured, evidence-checked (groundability) |
| Tools | fixed | selected from a registry, only when the brief justifies them |
| Output contract | none | generated (markdown + citations, or JSON fields) and enforced at runtime |
| Evals | benchmark or retrieval-only | generated end-to-end QA evals, validated, with dev/holdout split |
| Judge | single LLM judge | deterministic checks first, bias-defended LLM judge for ambiguous cases, self-test |
| Output | experiment metrics | runnable agent definition + honest report |
