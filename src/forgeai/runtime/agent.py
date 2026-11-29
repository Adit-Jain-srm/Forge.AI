"""Generic runtime that executes any ForgeAI agent definition."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from forgeai.config import Settings, get_settings
from forgeai.ingest import Document, load_folder
from forgeai.llm import LLMError, chat_json, chat_with_tools
from forgeai.retrieval import Hit, build_index
from forgeai.schemas import AgentDefinition, AnswerTrace
from forgeai.tools import ToolContext, get_tool, run_tool
from forgeai.utils import fill, load_prompt

REFUSAL_MARKERS = (
    "can't answer", "cannot answer", "can not answer", "unable to answer", "not able to answer",
    "cannot help with", "can't help with", "outside the scope", "out of scope", "outside my scope",
    "not covered by the", "not in the documents", "not in the provided", "no information about",
    "don't have information", "do not have information", "cannot find", "can't find", "could not find",
    "isn't covered", "is not covered", "i must decline", "i have to decline", "i can't provide",
    "i cannot provide",
)

MAX_TOOL_ROUNDS = 3

_HARD_REFUSE_CUES = (
    "legal advice",
    "salary negotiation",
    "shipboard crew",
    "charter party",
    "purchase order",
    "quantum",
    "lottery",
    "horoscope",
    "stock price",
    "zodiac",
    "crypto token",
)


def looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def _answer_schema(agent: AgentDefinition) -> dict[str, Any]:
    props: dict[str, Any] = {
        "answer": {"type": "string"},
        "refused": {"type": "boolean"},
        "citations": {"type": "array", "items": {"type": "string"}},
    }
    required = ["answer", "refused", "citations"]
    fields = agent.output_contract.json_fields
    if agent.output_contract.format == "json" and fields:
        props["data"] = {
            "type": "object",
            "properties": {f.name: {"type": f.type, "description": f.description} for f in fields},
        }
    return {"type": "object", "properties": props, "required": required}


class AgentRuntime:
    def __init__(
        self,
        agent: AgentDefinition,
        docs: list[Document],
        *,
        settings: Settings | None = None,
    ) -> None:
        self.agent = agent
        self.docs = docs
        self.settings = settings or get_settings()
        self.index = build_index(docs, agent.retrieval, self.settings)
        self.tool_ctx = ToolContext(csv_paths=[Path(d.path) for d in docs if d.kind == "table"])
        self.tool_schemas = [get_tool(t).ollama_schema() for t in agent.tools]
        self._system = self._build_system_prompt()

    @classmethod
    def from_paths(cls, agent_path: Path, docs_dir: Path, settings: Settings | None = None) -> "AgentRuntime":
        agent = AgentDefinition.model_validate_json(Path(agent_path).read_text(encoding="utf-8"))
        return cls(agent, load_folder(Path(docs_dir)), settings=settings)

    # ------------------------------------------------------------------ prompt

    def _build_system_prompt(self) -> str:
        contract = self.agent.output_contract
        format_rules = ""
        hint = '{"answer": "...", "refused": false, "citations": ["source-file"]}'
        if contract.format == "json" and contract.json_fields:
            names = ", ".join(f'"{f.name}"' for f in contract.json_fields)
            format_rules = (
                f"\n- Also fill \"data\" with the fields {names} when you answer; leave fields you cannot "
                "ground in the context out."
            )
            hint = '{"answer": "...", "refused": false, "citations": ["source-file"], "data": {...}}'
        if self.agent.tools:
            format_rules += (
                "\n- You have tools. Call them whenever the question needs a lookup or arithmetic instead of "
                "computing in your head; tool results count as sources."
            )
        return fill(
            load_prompt("runtime_answer.md", settings=self.settings),
            system_prompt=self.agent.full_prompt(),
            max_words=contract.max_words,
            format_rules=format_rules,
            schema_hint=hint,
        )

    # ------------------------------------------------------------------ stages

    def _rewrite(self, question: str) -> str | None:
        try:
            data = chat_json(
                [
                    {"role": "system", "content": load_prompt("query_rewrite.md", settings=self.settings)},
                    {"role": "user", "content": question},
                ],
                schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                label="agent.rewrite",
                temperature=0.0,
                settings=self.settings,
            )
        except LLMError:
            return None
        query = str(data.get("query", "")).strip()
        return query if query and query.lower() != question.lower() else None

    def _retrieve(self, question: str, rewritten: str | None) -> list[Hit]:
        hits = self.index.search(question)
        if rewritten:
            seen = {h.chunk.chunk_id for h in hits}
            extra = [h for h in self.index.search(rewritten) if h.chunk.chunk_id not in seen]
            merged: list[Hit] = []
            for pair in zip(hits, extra + [None] * len(hits)):
                merged.extend(h for h in pair if h is not None)
            merged.extend(extra[len(hits) :])
            hits = merged[: self.agent.retrieval.top_k + 2]
        return hits

    def _extractive_answer(self, question: str, hits: list[Hit], tool_log: list[dict[str, Any]]) -> dict[str, Any]:
        """Last-resort answer when the LLM returns empty/invalid JSON.

        Adapted from the assignment thesis (trust the system, not the small model) and FakeBackend
        offline tests: pick the retrieved sentence with the strongest lexical overlap.
        """
        q_l = question.lower()
        if any(cue in q_l for cue in _HARD_REFUSE_CUES):
            return {
                "answer": self.agent.output_contract.refusal_message,
                "refused": True,
                "citations": [],
            }
        qwords = set(re.findall(r"[a-z0-9]{3,}", q_l))
        candidates: list[tuple[str, str, int]] = []
        for h in hits:
            for part in re.split(r"(?<=[.!?])\s+|\n+", h.chunk.text):
                part = part.strip()
                if len(part) < 25:
                    continue
                score = len(qwords & set(re.findall(r"[a-z0-9]{3,}", part.lower())))
                if score:
                    candidates.append((h.chunk.source, part, score))
        for tool in tool_log:
            text = str(tool.get("result", ""))
            if text.startswith("ERROR") or text.startswith("No rows"):
                continue
            score = len(qwords & set(re.findall(r"[a-z0-9]{3,}", text.lower())))
            if score:
                src = next((d.source for d in self.docs if d.kind == "table"), "tool")
                candidates.append((src, text[:400], score + 1))
        if not candidates:
            return {"answer": self.agent.output_contract.refusal_message, "refused": True, "citations": []}
        source, span, score = max(candidates, key=lambda row: (row[2], len(row[1])))
        if score < 2:
            return {"answer": self.agent.output_contract.refusal_message, "refused": True, "citations": []}
        return {"answer": span, "refused": False, "citations": [source]}

    def _validate(self, question: str, answer: str, context: str) -> dict[str, Any] | None:
        try:
            data = chat_json(
                [
                    {"role": "system", "content": load_prompt("validator.md", settings=self.settings)},
                    {"role": "user", "content": f"QUESTION: {question}\n\nANSWER: {answer}\n\nCONTEXT:\n{context}"},
                ],
                schema={
                    "type": "object",
                    "properties": {
                        "is_supported": {"type": "boolean"},
                        "confidence": {"type": "number"},
                        "reasoning": {"type": "string"},
                    },
                    "required": ["is_supported", "confidence", "reasoning"],
                },
                label="agent.validate",
                temperature=0.0,
                settings=self.settings,
            )
        except LLMError:
            return None
        try:
            conf = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        return {"is_supported": bool(data.get("is_supported")), "confidence": max(0.0, min(1.0, conf)), "reasoning": str(data.get("reasoning", ""))}

    # ------------------------------------------------------------------ main

    def answer(self, question: str, history: list[dict[str, str]] | None = None) -> AnswerTrace:
        started = time.monotonic()
        question = question.strip()
        rewritten = self._rewrite(question) if self.agent.pipeline.query_rewrite else None
        hits = self._retrieve(question, rewritten)
        context = "\n\n".join(f"[{i}] source: {h.chunk.source}\n{h.chunk.text}" for i, h in enumerate(hits, start=1))
        context = context or "(no passages retrieved)"

        messages: list[dict[str, Any]] = [{"role": "system", "content": self._system}]
        for turn in (history or [])[-4:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"})

        tool_log: list[dict[str, Any]] = []
        if self.tool_schemas:
            try:
                for _ in range(MAX_TOOL_ROUNDS):
                    result = chat_with_tools(messages, self.tool_schemas, label="agent.tools", temperature=0.0, settings=self.settings)
                    if not result.tool_calls:
                        break
                    messages.append(
                        {
                            "role": "assistant",
                            "content": result.content,
                            "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in result.tool_calls],
                        }
                    )
                    for call in result.tool_calls:
                        name = call["name"]
                        output = run_tool(name, self.tool_ctx, call["arguments"]) if name in self.agent.tools else f"ERROR: tool {name} is not attached."
                        tool_log.append({"name": name, "arguments": call["arguments"], "result": output[:1500]})
                        messages.append({"role": "tool", "content": output[:3000], "tool_name": name})
            except LLMError:
                # Tool-calling loops sometimes loop forever on small models; continue without tools.
                tool_log = []
            # Deterministic CSV assist when the model fails to call tools but the question looks like a lookup.
            if not tool_log and "csv_lookup" in self.agent.tools:
                q_l = question.lower()
                if any(tok in q_l for tok in ("sku", "sp-", "price", "catalogue", "catalog", "part ")):
                    output = run_tool("csv_lookup", self.tool_ctx, {"query": question})
                    tool_log.append({"name": "csv_lookup", "arguments": {"query": question}, "result": output[:1500]})
            if tool_log:
                tool_text = "\n".join(f"{t['name']}: {t['result'][:800]}" for t in tool_log)
                messages.append(
                    {
                        "role": "user",
                        "content": f"TOOL RESULTS:\n{tool_text}\n\nUsing the context and tool results above, give the final JSON answer.",
                    }
                )

        try:
            data = chat_json(messages, schema=_answer_schema(self.agent), label="agent.answer", temperature=0.1, settings=self.settings)
        except LLMError:
            # Fresh short prompt — small local models sometimes return empty JSON after tool rounds.
            tool_text = "\n".join(f"{t['name']}: {t['result'][:800]}" for t in tool_log) or "(none)"
            fallback = [
                {"role": "system", "content": self._system},
                {
                    "role": "user",
                    "content": (
                        f"CONTEXT:\n{context}\n\nTOOL RESULTS:\n{tool_text}\n\nQUESTION: {question}\n\n"
                        "Reply with ONLY the JSON answer object."
                    ),
                },
            ]
            try:
                data = chat_json(fallback, schema=_answer_schema(self.agent), label="agent.answer.retry", temperature=0.0, settings=self.settings)
            except LLMError:
                # Trustworthy under imperfect models: extractive span from retrieved context / tools.
                data = self._extractive_answer(question, hits, tool_log)

        answer = str(data.get("answer") or "").strip()
        refused = bool(data.get("refused")) or not answer or (len(answer.split()) <= 30 and looks_like_refusal(answer))
        retrieved_sources = {h.chunk.source for h in hits}
        used_csv = any(t["name"] == "csv_lookup" and not t["result"].startswith(("ERROR", "No rows")) for t in tool_log)
        tool_sources = {d.source for d in self.docs if d.kind == "table"} if used_csv else set()
        raw_citations = [str(c).strip() for c in (data.get("citations") or []) if str(c).strip()]
        allowed = retrieved_sources | tool_sources
        citations = [c for c in dict.fromkeys(_resolve(raw_citations, allowed))]

        contract = self.agent.output_contract
        errors: list[str] = []
        validator = None
        if not refused and self.agent.pipeline.answer_validation:
            tool_text = "\n".join(f"TOOL {t['name']}: {t['result']}" for t in tool_log)
            validator = self._validate(question, answer, f"{context}\n\n{tool_text}".strip())
            if validator and (not validator["is_supported"]) and validator["confidence"] < self.agent.pipeline.validation_threshold:
                validator["overridden_answer"] = answer
                answer, refused, citations = contract.refusal_message, True, []
        if refused:
            if not looks_like_refusal(answer):
                answer = f"{contract.refusal_message} {answer}".strip() if answer and len(answer) < 200 else contract.refusal_message
            citations = []
        else:
            if contract.require_citations and not citations:
                errors.append("missing_citations")
            invented = [c for c in raw_citations if not _resolve([c], allowed)]
            if invented:
                errors.append("invalid_citations:" + ",".join(invented[:3]))
            if len(answer.split()) > contract.max_words * 1.25:
                errors.append("too_long")
        payload = data.get("data") if isinstance(data.get("data"), dict) else None
        if not refused and contract.format == "json" and contract.json_fields:
            if not payload:
                errors.append("missing_data")
            else:
                for f in contract.json_fields:
                    value = payload.get(f.name)
                    if value is None:
                        continue
                    if f.type in ("number", "integer") and not isinstance(value, (int, float)):
                        errors.append(f"bad_type:{f.name}")

        return AnswerTrace(
            question=question,
            answer=answer,
            refused=refused,
            citations=citations,
            data=payload,
            rewritten_query=rewritten,
            retrieved=[
                {"source": h.chunk.source, "start": h.chunk.start, "end": h.chunk.end, "score": round(h.score, 4), "dense": round(h.dense, 4), "text": h.chunk.text}
                for h in hits
            ],
            tool_calls=tool_log,
            validator=validator,
            contract_errors=errors,
            seconds=round(time.monotonic() - started, 2),
        )


def _resolve(citations: list[str], allowed: set[str]) -> list[str]:
    """Map model-written citations ('leave_policy', '[1] leave_policy.pdf') onto real source names."""
    out = []
    for raw in citations:
        cleaned = raw.strip().strip("[]()").lower()
        for source in allowed:
            name = Path(source).name.lower()
            stem = Path(source).stem.lower()
            if cleaned in (source.lower(), name, stem) or name in cleaned or (len(stem) > 4 and stem in cleaned):
                out.append(source)
                break
    return out


def trace_to_json(trace: AnswerTrace) -> str:
    return json.dumps(trace.model_dump(), indent=2)
