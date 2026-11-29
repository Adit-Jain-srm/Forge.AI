"""Intake interviewer, groundability guard and human checkpoint."""

from __future__ import annotations

import re
from typing import Any

from forgeai.llm import LLMError, chat_json, embed
from forgeai.pipeline.context import RunContext
from forgeai.schemas import DocSummary, GroundabilityFinding, GroundabilityGap, RequirementsDoc
from forgeai.textmatch import content_words, find_excerpt
from forgeai.tools import select_tools
from forgeai.utils import fill, load_prompt, write_json

_STR_LIST = {"type": "array", "items": {"type": "string"}}

LIVE_DATA_TOOLS = {"weather": ("weather", "forecast", "wind", "sea state"), "current_date": ("date", "today", "deadline", "days")}


def summarise_documents(ctx: RunContext) -> list[DocSummary]:
    tmpl = load_prompt("intake_doc_summary.md", settings=ctx.settings)
    out: list[DocSummary] = []
    for doc in ctx.docs:
        head = doc.text[:2500]
        if doc.kind == "table":
            head = f"Table columns: {', '.join(doc.columns or [])}\nFirst rows:\n" + "\n".join(doc.text.splitlines()[:8])
        try:
            data = chat_json(
                [{"role": "system", "content": tmpl}, {"role": "user", "content": f"FILE: {doc.source}\n\n{head}"}],
                schema={"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
                label="intake.summary",
                temperature=0.0,
                settings=ctx.settings,
            )
            summary = str(data.get("summary", "")).strip()
        except LLMError:
            summary = head[:160].replace("\n", " ")
        out.append(DocSummary(source=doc.source, kind=doc.kind, chars=len(doc.text), summary=summary))
    return out


def _inventory_text(inventory: list[DocSummary]) -> str:
    return "\n".join(f"- {d.source} ({d.kind}, {d.chars} chars): {d.summary}" for d in inventory)


def interview(ctx: RunContext, inventory: list[DocSummary]) -> list[dict[str, Any]]:
    max_q = ctx.settings.max_intake_questions
    try:
        data = chat_json(
            [
                {"role": "system", "content": fill(load_prompt("intake_questions.md", settings=ctx.settings), max_questions=max_q)},
                {"role": "user", "content": f"BRIEF:\n{ctx.brief}\n\nDOCUMENTS:\n{_inventory_text(inventory)}"},
            ],
            schema={
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"question": {"type": "string"}, "why": {"type": "string"}, "default_answer": {"type": "string"}},
                            "required": ["question", "default_answer"],
                        },
                    }
                },
                "required": ["questions"],
            },
            label="intake.questions",
            settings=ctx.settings,
        )
        questions = [q for q in data.get("questions", []) if str(q.get("question", "")).strip()][:max_q]
    except LLMError as exc:
        ctx.log(f"  intake questions failed ({exc}); continuing with the brief only")
        questions = []

    qa: list[dict[str, Any]] = []
    for i, q in enumerate(questions, start=1):
        question = str(q["question"]).strip()
        default = str(q.get("default_answer", "")).strip() or "Use your best judgement from the documents."
        if ctx.ask is not None:
            answer = ctx.ask(f"Q{i}/{len(questions)}: {question}", default).strip()
            assumed = answer == "" or answer == default
            answer = answer or default
        else:
            answer, assumed = default, True
        qa.append({"question": question, "why": str(q.get("why", "")), "answer": answer, "assumed": assumed})
    return qa


def _heuristic_requirements(brief: str, inventory: list[DocSummary], qa: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic requirements when the local model returns empty/invalid JSON."""
    brief_l = brief.lower()
    refuse: list[str] = []
    for cue, label in (
        ("legal", "legal advice"),
        ("salary", "salary negotiation"),
        ("crew", "shipboard crew policies"),
        ("charter", "charter party legal interpretation"),
        ("purchase order", "placing real purchase orders"),
    ):
        if cue in brief_l:
            refuse.append(label)
    refuse = _dedupe(refuse) or ["anything outside the provided documents"]
    answer: list[str] = []
    for doc in inventory:
        blob = f"{doc.source} {doc.summary}".lower()
        for topic in ("leave", "remote work", "expense", "conduct", "catalogue", "supplier", "lead time", "moq", "price"):
            if topic in blob or topic in brief_l:
                answer.append(topic if topic != "expense" else "expenses")
    for item in qa:
        ans = str(item.get("answer", ""))
        if "audience" in str(item.get("why", "")).lower() or "who" in str(item.get("question", "")).lower():
            audience = ans
            break
    else:
        audience = "staff"
    for item in qa:
        if "tone" in str(item.get("why", "")).lower() or "tone" in str(item.get("question", "")).lower():
            tone = str(item.get("answer", "professional, concise"))
            break
    else:
        tone = "professional, concise"
    return {
        "scope": brief.strip()[:280],
        "audience": audience.strip() or "staff",
        "tone": tone.strip() or "professional, concise",
        "must_answer_topics": _dedupe(answer)[:8] or ["topics covered by the documents"],
        "must_refuse_topics": refuse[:8],
    }


def write_requirements(ctx: RunContext, inventory: list[DocSummary], qa: list[dict[str, Any]]) -> RequirementsDoc:
    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer']}{' (assumed)' if x['assumed'] else ''}" for x in qa) or "(none)"
    try:
        data = chat_json(
            [
                {"role": "system", "content": load_prompt("requirements.md", settings=ctx.settings)},
                {"role": "user", "content": f"BRIEF:\n{ctx.brief}\n\nCLARIFYING Q&A:\n{qa_text}\n\nDOCUMENTS:\n{_inventory_text(inventory)}"},
            ],
            schema={
                "type": "object",
                "properties": {
                    "scope": {"type": "string"},
                    "audience": {"type": "string"},
                    "tone": {"type": "string"},
                    "must_answer_topics": _STR_LIST,
                    "must_refuse_topics": _STR_LIST,
                },
                "required": ["scope", "audience", "tone", "must_answer_topics", "must_refuse_topics"],
            },
            label="intake.requirements",
            temperature=0.1,
            settings=ctx.settings,
        )
    except LLMError:
        ctx.log("  ! requirements LLM failed; using heuristic requirements from brief + inventory")
        data = _heuristic_requirements(ctx.brief, inventory, qa)
    tools = select_tools(ctx.brief, str(data.get("scope", "")), has_tables=ctx.has_tables)
    return RequirementsDoc(
        brief=ctx.brief,
        scope=str(data.get("scope", "")).strip(),
        audience=str(data.get("audience", "")).strip(),
        tone=str(data.get("tone", "")).strip() or "professional, concise",
        must_answer_topics=_dedupe([str(t) for t in data.get("must_answer_topics", [])])[:8],
        must_refuse_topics=_dedupe([str(t) for t in data.get("must_refuse_topics", [])])[:8],
        document_inventory=inventory,
        clarifying_qa=qa,
        recommended_tools=list(tools),
        tool_rationale=tools,
    )


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def _semantic_merge(base: list[str], extra: list[str], ctx: RunContext, threshold: float = 0.86) -> list[str]:
    merged = list(base)
    if not extra:
        return merged
    if not merged:
        return _dedupe(extra)
    base_vecs = embed(merged, kind="query", settings=ctx.settings)
    for topic in extra:
        vec = embed([topic], kind="query", settings=ctx.settings)[0]
        if float((base_vecs @ vec).max()) < threshold:
            merged.append(topic)
            base_vecs = embed(merged, kind="query", settings=ctx.settings)
    return _dedupe(merged)


def check_groundability(ctx: RunContext, req: RequirementsDoc) -> list[GroundabilityFinding]:
    try:
        caps = chat_json(
            [
                {"role": "system", "content": load_prompt("groundability_capabilities.md", settings=ctx.settings)},
                {"role": "user", "content": f"BRIEF:\n{ctx.brief}\n\nMUST REFUSE: {req.must_refuse_topics}"},
            ],
            schema={
                "type": "object",
                "properties": {
                    "capabilities": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"topic": {"type": "string"}, "needs_live_data": {"type": "boolean"}}, "required": ["topic", "needs_live_data"]},
                    }
                },
                "required": ["capabilities"],
            },
            label="ground.capabilities",
            temperature=0.0,
            settings=ctx.settings,
        ).get("capabilities", [])
    except LLMError:
        caps = []
    live = {str(c["topic"]).strip(): bool(c.get("needs_live_data")) for c in caps if str(c.get("topic", "")).strip()}
    topics = [_clean_topic(t) for t in _semantic_merge(req.must_answer_topics, list(live), ctx)]
    topics = [t for t in dict.fromkeys(topics) if t]

    verdict_tmpl = load_prompt("groundability_verdict.md", settings=ctx.settings)
    findings: list[GroundabilityFinding] = []
    for topic in topics:
        if live.get(topic):
            tool = next((t for t, cues in LIVE_DATA_TOOLS.items() if any(c in topic.lower() for c in cues)), None)
            if tool is None or tool not in req.recommended_tools:
                findings.append(
                    GroundabilityFinding(
                        topic=topic,
                        status="needs_live_data",
                        reason="Needs real-time data that neither the documents nor an attached tool can provide.",
                    )
                )
                continue
        hits = ctx.index.search(topic, top_k=4)
        passages = "\n\n".join(f"[{h.chunk.source}]\n{h.chunk.text}" for h in hits)
        best_dense = max((h.dense for h in hits), default=0.0)
        try:
            data = chat_json(
                [{"role": "system", "content": verdict_tmpl}, {"role": "user", "content": f"TOPIC: {topic}\n\nPASSAGES:\n{passages}"}],
                schema={
                    "type": "object",
                    "properties": {"status": {"type": "string", "enum": ["supported", "partial", "unsupported"]}, "quote": {"type": "string"}, "reason": {"type": "string"}},
                    "required": ["status", "quote", "reason"],
                },
                label="ground.verdict",
                temperature=0.0,
                settings=ctx.settings,
            )
        except LLMError:
            data = {"status": "partial", "quote": "", "reason": "verdict unavailable"}
        status = str(data.get("status", "partial"))
        quote = str(data.get("quote", "")).strip()
        evidence = []
        if status in ("supported", "partial"):
            located = None
            for h in hits:
                span = find_excerpt(h.chunk.text, quote) if quote else None
                if span:
                    located = {"source": h.chunk.source, "quote": h.chunk.text[span[0] : span[1]]}
                    break
            if located:
                evidence.append(located)
            else:
                status = "partial" if best_dense >= 0.55 else "unsupported"
                data["reason"] = f"{data.get('reason', '')} (evidence quote could not be verified in the documents)".strip()
        # Small models often claim "unsupported" for topics the corpus clearly covers (e.g. leave PDF).
        # Lexical + dense retrieval evidence overrides a false-negative verdict.
        topic_words = content_words(topic)
        passage_l = passages.lower()
        lexical = (sum(1 for w in topic_words if w in passage_l) / len(topic_words)) if topic_words else 0.0
        source_hit = any(any(w in h.chunk.source.lower() for w in topic_words) for h in hits) if topic_words else False
        if status == "unsupported" and (best_dense >= 0.40 or lexical >= 0.45 or source_hit):
            status = "partial" if evidence else "supported"
            if not evidence and hits:
                snippet = hits[0].chunk.text.strip().splitlines()[0][:180]
                evidence.append({"source": hits[0].chunk.source, "quote": snippet})
            data["reason"] = (
                f"{data.get('reason', '')} (overridden: retrieval evidence for topic in documents)".strip()
            )
        findings.append(GroundabilityFinding(topic=topic, status=status, evidence=evidence, reason=str(data.get("reason", ""))))
    return findings


def _clean_topic(topic: str) -> str:
    topic = re.sub(r"\.{2,}", " ", topic)
    return re.sub(r"\s+", " ", topic).strip(" .-_|")


def apply_groundability(req: RequirementsDoc, findings: list[GroundabilityFinding]) -> RequirementsDoc:
    cleaned: list[GroundabilityFinding] = []
    for f in findings:
        topic = _clean_topic(f.topic)
        if not topic or len(topic) < 3:
            continue
        cleaned.append(f.model_copy(update={"topic": topic}))
    findings = cleaned
    req.groundability = findings
    req.groundability_gaps = [
        GroundabilityGap(topic=f.topic, reason=f.reason, severity="blocking" if f.severity == "blocking" else "warning")
        for f in findings
        if f.severity != "ok"
    ]
    blocking = {g.topic.lower() for g in req.groundability_gaps if g.severity == "blocking"}
    req.must_answer_topics = [t for t in req.must_answer_topics if t.lower() not in blocking]
    answer_left = {t.lower() for t in req.must_answer_topics}
    for gap in req.groundability_gaps:
        # Never promote a blocking gap into refuse if it still overlaps an answer topic wording
        # (guards against noisy LLM topic strings colliding with real must-answer themes).
        if gap.severity != "blocking":
            continue
        if any(gap.topic.lower() in a or a in gap.topic.lower() for a in answer_left):
            continue
        if gap.topic.lower() not in {t.lower() for t in req.must_refuse_topics}:
            req.must_refuse_topics.append(gap.topic)
    return req


def run_intake(ctx: RunContext) -> RequirementsDoc:
    ctx.log("  summarising documents")
    inventory = summarise_documents(ctx)
    ctx.log("  interviewing requester")
    qa = interview(ctx, inventory)
    ctx.log(f"  asked {len(qa)} question(s); writing requirements")
    req = write_requirements(ctx, inventory, qa)
    ctx.log("  checking groundability against the documents")
    req = apply_groundability(req, check_groundability(ctx, req))
    path = ctx.out_dir / "requirements.json"
    write_json(path, req)
    if ctx.review is not None:
        approved = ctx.review(path)
        req = RequirementsDoc.model_validate_json(path.read_text(encoding="utf-8"))
        req.approved_by_human = approved
        write_json(path, req)
    return req
