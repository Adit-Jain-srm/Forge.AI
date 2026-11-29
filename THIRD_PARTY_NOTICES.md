# Third-party notices

ForgeAI adapts ideas and code from the following open-source projects. Research clones live in
`research/` (git-ignored) and are not redistributed.

| Project | License | What ForgeAI uses | Where |
|---------|---------|-------------------|-------|
| [SamSpectre/autoRAG](https://github.com/SamSpectre/autoRAG) | MIT, (c) 2026 Sam Sehgal | Fixed/sentence/paragraph chunking strategies; config-hash index staleness; answer-validator stage and prompt; keep/discard optimizer protocol with `results.tsv`; CRAG-style score (accuracy - hallucination rate) | `src/forgeai/ingest/chunking.py`, `src/forgeai/prompts/validator.md`, `src/forgeai/pipeline/optimizer.py`, `src/forgeai/pipeline/judge.py` |
| [daly2211/autoretrieval](https://github.com/daly2211/autoretrieval) | MIT, (c) 2026 Mohamed Ali Chebbi | Verbatim excerpt search (`rigorous_document_search`), character-range utilities and span-overlap scoring, question/excerpt similarity filter, embedding de-duplication of generated questions | `src/forgeai/textmatch.py`, `src/forgeai/pipeline/evals.py` |
| [tathadn/multi-agent-codegen](https://github.com/tathadn/multi-agent-codegen) | MIT, (c) 2026 Tathagata Debnath | Budget tracker pattern (per-stage usage, hard limit), bounded revise loop | `src/forgeai/budget.py`, `src/forgeai/pipeline/optimizer.py` |
| [Laib00/Agentic-Rag](https://github.com/Laib00/Agentic-Rag) | No license file | Idea only (hybrid dense + BM25 retrieval fused with Reciprocal Rank Fusion). No code copied; ForgeAI's implementation is original. | `src/forgeai/retrieval/` |
| [the-open-agent/openagent](https://github.com/the-open-agent/openagent) | Apache-2.0 | Architecture reference only (tool registry / provider abstraction). Go codebase; no code copied. | n/a |
| [aidless/ai-agent-playground](https://github.com/aidless/ai-agent-playground) | MIT | Reviewed for evaluation-gate / rollback ideas; no code copied. | n/a |

## MIT License text (applies to the adapted portions above)

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
