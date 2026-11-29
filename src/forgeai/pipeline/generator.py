"""Agent compiler: requirements + documents -> declarative agent definition (+ prompt variants)."""

from __future__ import annotations

import re
import statistics

from forgeai.llm import LLMError, chat_json
from forgeai.pipeline.context import RunContext
from forgeai.schemas import (
    AgentDefinition,
    JsonField,
    OutputContract,
    PipelineConfig,
    RequirementsDoc,
    RetrievalConfig,
)
from forgeai.utils import fill, load_prompt, slugify

STYLES = ("strict", "helpful", "concise")
_ID_RE = re.compile(r"\b[A-Z]{2,}[-_]?\d{2,}\b")
_STRUCTURED_CUES = ("json", "structured", "fields", "table format", "tabular", "form", "spreadsheet output")


def choose_retrieval(ctx: RunContext) -> RetrievalConfig:
    lengths = [len(d.text) for d in ctx.docs if d.kind == "text"] or [2000]
    median = statistics.median(lengths)
    has_ids = ctx.has_tables or any(_ID_RE.search(d.text) for d in ctx.docs)
    chunk_size = 500 if median < 4000 else 800 if median < 40000 else 1000
    return RetrievalConfig(
        chunk_strategy="paragraph",
        chunk_size=chunk_size,
        chunk_overlap=max(60, chunk_size // 6),
        top_k=6 if has_ids else 5,
        search_type="hybrid",
    )


def _scaffold(req: RequirementsDoc) -> str:
    answer = "\n".join(f"- {t}" for t in req.must_answer_topics) or "- the topics covered by your documents"
    refuse = "\n".join(f"- {t}" for t in req.must_refuse_topics) or "- anything not covered by your documents"
    gaps = [g for g in req.groundability_gaps if g.severity == "blocking"]
    gap_text = ""
    if gaps:
        gap_text = "\n\nKNOWN GAPS — the documents do not cover these; refuse instead of guessing:\n" + "\n".join(
            f"- {g.topic}: {g.reason}" for g in gaps
        )
    return (
        f"AUDIENCE: {req.audience}\nSCOPE: {req.scope}\nTONE: {req.tone}\n\n"
        f"ANSWER questions about (when your documents cover them):\n{answer}\n\n"
        f"REFUSE questions about:\n{refuse}{gap_text}"
    )


def persona(ctx: RunContext, req: RequirementsDoc, style: str, description: str) -> str:
    try:
        data = chat_json(
            [
                {"role": "system", "content": fill(load_prompt("prompt_variant.md", settings=ctx.settings), style=style)},
                {"role": "user", "content": f"ASSISTANT: {description}\nAUDIENCE: {req.audience}\nSCOPE: {req.scope}\nTONE: {req.tone}"},
            ],
            schema={"type": "object", "properties": {"persona": {"type": "string"}}, "required": ["persona"]},
            label="gen.persona",
            temperature=0.5,
            settings=ctx.settings,
        )
        text = str(data.get("persona", "")).strip()
    except LLMError:
        text = ""
    if len(text) < 40:
        text = f"You are an assistant for {req.audience}. {req.scope} Answer only from your documents."
    return text


def compose_prompt(persona_text: str, req: RequirementsDoc) -> str:
    return f"{persona_text}\n\n{_scaffold(req)}"


def generate_agent(ctx: RunContext, req: RequirementsDoc) -> tuple[AgentDefinition, list[tuple[str, str]]]:
    """Return the base definition and [(style, system_prompt)] candidates for the tournament."""
    try:
        meta = chat_json(
            [
                {"role": "system", "content": load_prompt("agent_generator.md", settings=ctx.settings)},
                {"role": "user", "content": f"BRIEF:\n{req.brief}\n\nREQUIREMENTS:\n{req.model_dump_json(include={'scope', 'audience', 'tone', 'must_answer_topics', 'must_refuse_topics'}, indent=1)}"},
            ],
            schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "json_fields": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"name": {"type": "string"}, "type": {"type": "string"}, "description": {"type": "string"}}, "required": ["name"]},
                    },
                },
                "required": ["name", "description", "json_fields"],
            },
            label="gen.agent",
            temperature=0.2,
            settings=ctx.settings,
        )
    except LLMError:
        topic = (req.must_answer_topics[0] if req.must_answer_topics else "policy").replace(" ", "_")
        meta = {
            "name": f"{slugify(req.audience or 'staff', 20)}_{slugify(topic, 20)}_assistant",
            "description": req.scope or f"Assistant for {req.audience}",
            "json_fields": [],
        }

    brief_l = req.brief.lower()
    wants_structured = any(c in brief_l for c in _STRUCTURED_CUES)
    fields: list[JsonField] = []
    if wants_structured:
        for f in meta.get("json_fields") or []:
            ftype = str(f.get("type", "string"))
            fields.append(
                JsonField(
                    name=slugify(str(f.get("name", "field")), 30),
                    type=ftype if ftype in ("string", "number", "integer", "boolean") else "string",
                    description=str(f.get("description", "")),
                )
            )
    tools = list(req.recommended_tools)
    archetype = "structured_lookup" if fields else ("rag_with_tools" if tools else "rag_qa")
    description = str(meta.get("description") or req.scope).strip()
    fallback_name = f"{slugify(req.audience or 'staff', 16)}_{slugify((req.must_answer_topics or ['assistant'])[0], 16)}_assistant"
    raw_name = str(meta.get("name") or "").strip()
    # Prefer short generated names; long brief-slugs are a smell when the LLM echoed the brief.
    name = slugify(raw_name if raw_name and len(raw_name) <= 48 else fallback_name, 48)

    candidates = [(style, compose_prompt(persona(ctx, req, style, description), req)) for style in STYLES[: ctx.settings.tournament_variants]]
    agent = AgentDefinition(
        name=name,
        archetype=archetype,
        description=description,
        system_prompt=candidates[0][1],
        retrieval=choose_retrieval(ctx),
        pipeline=PipelineConfig(),
        tools=tools,
        tool_rationale=dict(req.tool_rationale),
        output_contract=OutputContract(
            format="json" if fields else "markdown",
            require_citations=True,
            max_words=220 if not fields else 150,
            json_fields=fields,
        ),
        documents=[d.source for d in ctx.docs],
        provenance={"model": ctx.settings.llm_model, "embed_model": ctx.settings.embed_model, "style": candidates[0][0]},
    )
    return agent, candidates
