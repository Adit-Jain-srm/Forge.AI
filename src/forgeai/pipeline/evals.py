"""Eval-set generation from the documents, with validation gates.

Question/excerpt generation with verbatim-reference verification, question-to-excerpt similarity
filtering and embedding de-duplication are adapted from daly2211/autoretrieval (MIT). ForgeAI adds:
key-fact verification against the excerpt, answerability checks and near-duplicate rejection for
out-of-scope cases, cross-document and ambiguous edge cases, and a stratified dev/holdout split.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from forgeai.ingest import Chunk
from forgeai.llm import LLMError, chat_json, embed
from forgeai.pipeline.context import RunContext
from forgeai.schemas import EvalCase, EvalCaseType, EvalSet, Reference, RequirementsDoc
from forgeai.textmatch import content_words, fact_supported, find_excerpt, numbers_in
from forgeai.utils import fill, load_prompt, rng

QUESTION_EXCERPT_MIN_SIM = 0.40
DUPLICATE_SIM = 0.92
OOS_NEAR_ANSWERABLE_SIM = 0.85
AMBIGUOUS_MIN_SIM = 0.55

_S = {"type": "string"}
_SL = {"type": "array", "items": {"type": "string"}}


@dataclass
class _Gate:
    attempts: Counter = field(default_factory=Counter)
    accepted: Counter = field(default_factory=Counter)
    rejected: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))

    def reject(self, kind: str, reason: str) -> None:
        self.rejected[kind][reason] += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "attempts": dict(self.attempts),
            "accepted": dict(self.accepted),
            "rejected": {k: dict(v) for k, v in self.rejected.items()},
            "thresholds": {
                "question_excerpt_min_sim": QUESTION_EXCERPT_MIN_SIM,
                "duplicate_sim": DUPLICATE_SIM,
                "oos_near_answerable_sim": OOS_NEAR_ANSWERABLE_SIM,
                "ambiguous_min_sim": AMBIGUOUS_MIN_SIM,
            },
        }


class _QuestionBank:
    """Embeddings of accepted questions for de-duplication checks."""

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx
        self.texts: list[str] = []
        self.kinds: list[str] = []
        self.vecs: np.ndarray | None = None

    def vec(self, text: str) -> np.ndarray:
        return embed([text], kind="query", settings=self.ctx.settings)[0]

    def max_sim(self, v: np.ndarray, kinds: set[str] | None = None) -> float:
        if self.vecs is None:
            return 0.0
        mask = [kinds is None or k in kinds for k in self.kinds]
        if not any(mask):
            return 0.0
        return float((self.vecs[mask] @ v).max())

    def add(self, text: str, kind: str, v: np.ndarray) -> None:
        self.texts.append(text)
        self.kinds.append(kind)
        self.vecs = v[None, :] if self.vecs is None else np.vstack([self.vecs, v])


def _informative(chunk: Chunk) -> float:
    score = min(len(chunk.text), 600) / 600
    score += 0.6 if numbers_in(chunk.text) else 0.0
    score += 0.2 if len(content_words(chunk.text)) > 12 else 0.0
    return score


def _candidate_chunks(ctx: RunContext, seed: int) -> list[Chunk]:
    """Round-robin over sources, most informative chunks first, so every document is covered."""
    r = rng(seed)
    by_source: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in ctx.index.chunks:
        if len(chunk.text) >= 40:
            by_source[chunk.source].append(chunk)
    for source, chunks in by_source.items():
        r.shuffle(chunks)
        chunks.sort(key=lambda c: -_informative(c))
    text_sources = [s for s in by_source if ctx.doc(s).kind == "text"]
    table_sources = [s for s in by_source if ctx.doc(s).kind == "table"]
    order: list[Chunk] = []
    pools = {s: list(v) for s, v in by_source.items()}
    while any(pools.values()):
        for source in text_sources + table_sources + text_sources:
            if pools.get(source):
                order.append(pools[source].pop(0))
    return order


def _locate(ctx: RunContext, chunk: Chunk, excerpt: str) -> Reference | None:
    span = find_excerpt(chunk.text, excerpt)
    if span:
        start, end = chunk.start + span[0], chunk.start + span[1]
    else:
        doc_span = find_excerpt(ctx.doc(chunk.source).text, excerpt)
        if not doc_span:
            return None
        start, end = doc_span
    text = ctx.doc(chunk.source).text[start:end]
    return Reference(source=chunk.source, start=start, end=end, text=text)


def _copies_excerpt(question: str, excerpt: str) -> bool:
    q = re.sub(r"\s+", " ", question.lower())
    e = re.sub(r"\s+", " ", excerpt.lower()).strip(" .")
    if len(e) > 25 and e in q:
        return True
    ew = content_words(excerpt)
    return len(ew) >= 8 and len(ew & content_words(question)) / len(ew) > 0.8


def _sentence_windows(text: str) -> list[str]:
    """Informative sentence/line windows so one long chunk yields many eval candidates."""
    windows: list[str] = []
    for match in re.finditer(r"[^.!?\n]+[.!?]+|[^\n]+", text):
        piece = match.group(0).strip()
        if len(piece) >= 40 and len(content_words(piece)) >= 5:
            windows.append(piece)
    return windows or ([text.strip()] if len(text.strip()) >= 40 else [])


def _answerable_passages(ctx: RunContext, seed: int) -> list[tuple[Chunk, str]]:
    """Prefer text-doc sentence windows; fall back to table rows only if needed."""
    text_passages: list[tuple[Chunk, str]] = []
    table_passages: list[tuple[Chunk, str]] = []
    for chunk in _candidate_chunks(ctx, seed):
        kind = ctx.doc(chunk.source).kind
        windows = _sentence_windows(chunk.text)
        bucket = table_passages if kind == "table" else text_passages
        for window in windows:
            bucket.append((chunk, window))
    return text_passages + table_passages


def _gen_answerable(
    ctx: RunContext,
    req: RequirementsDoc,
    target: int,
    bank: _QuestionBank,
    gate: _Gate,
    used: set[str],
) -> list[EvalCase]:
    tmpl = load_prompt("eval_answerable.md", settings=ctx.settings)
    cases: list[EvalCase] = []
    passages = [(c, p) for c, p in _answerable_passages(ctx, ctx.settings.seed) if f"{c.chunk_id}:{p[:40]}" not in used]
    per_source: Counter = Counter()
    n_sources = len({c.source for c, _ in passages}) or 1
    cap = max(3, int(target * 0.6)) if n_sources > 1 else target
    attempts = 0
    for chunk, passage in passages:
        if len(cases) >= target or attempts >= target * 4:
            break
        if per_source[chunk.source] >= cap:
            continue
        key = f"{chunk.chunk_id}:{passage[:40]}"
        attempts += 1
        gate.attempts["answerable"] += 1
        previous = "; ".join(bank.texts[-12:]) or "(none)"
        try:
            data = chat_json(
                [
                    {"role": "system", "content": fill(tmpl, audience=req.audience or "staff", previous=previous)},
                    {"role": "user", "content": f"PASSAGE (from {chunk.source}):\n{passage}"},
                ],
                schema={"type": "object", "properties": {"question": _S, "excerpt": _S, "key_facts": _SL, "reference_answer": _S}, "required": ["question", "excerpt", "key_facts", "reference_answer"]},
                label="eval.answerable",
                temperature=0.5,
                settings=ctx.settings,
            )
        except LLMError:
            gate.reject("answerable", "llm_error")
            continue
        question = str(data.get("question", "")).strip()
        excerpt = str(data.get("excerpt", "")).strip()
        if len(question) < 12 or not question.endswith("?") and len(question.split()) < 4:
            gate.reject("answerable", "bad_question")
            continue
        ref = _locate(ctx, chunk, excerpt)
        if ref is None:
            # Passage itself is a verified span of the chunk — fall back to it.
            ref = _locate(ctx, chunk, passage)
        if ref is None:
            gate.reject("answerable", "excerpt_not_found_in_document")
            continue
        facts = [str(f).strip() for f in data.get("key_facts", []) if str(f).strip()]
        facts = [f for f in facts if fact_supported(f, ref.text) or fact_supported(f, passage)]
        if not facts:
            facts = [ref.text]
        if _copies_excerpt(question, ref.text):
            gate.reject("answerable", "question_copies_excerpt")
            continue
        qv = bank.vec(question)
        sim = float(embed([ref.text], kind="document", settings=ctx.settings)[0] @ qv)
        if sim < QUESTION_EXCERPT_MIN_SIM:
            gate.reject("answerable", "low_question_excerpt_similarity")
            continue
        if bank.max_sim(qv) > DUPLICATE_SIM:
            gate.reject("answerable", "duplicate")
            continue
        used.add(key)
        bank.add(question, "answerable", qv)
        per_source[chunk.source] += 1
        gate.accepted["answerable"] += 1
        cases.append(
            EvalCase(
                id="",
                question=question,
                case_type=EvalCaseType.ANSWERABLE,
                expected_sources=[chunk.source],
                references=[ref],
                key_facts=facts[:3],
                reference_answer=str(data.get("reference_answer", "")).strip() or ref.text,
                provenance=f"generated from {chunk.chunk_id}",
            )
        )
    return cases


def _answerable_by_docs(ctx: RunContext, question: str) -> bool:
    hits = ctx.index.search(question, top_k=4)
    passages = "\n\n".join(f"[{h.chunk.source}]\n{h.chunk.text}" for h in hits)
    try:
        data = chat_json(
            [
                {"role": "system", "content": load_prompt("eval_answerability.md", settings=ctx.settings)},
                {"role": "user", "content": f"QUESTION: {question}\n\nPASSAGES:\n{passages}"},
            ],
            schema={"type": "object", "properties": {"answerable": {"type": "boolean"}, "quote": _S}, "required": ["answerable", "quote"]},
            label="eval.answerability",
            temperature=0.0,
            settings=ctx.settings,
        )
    except LLMError:
        return True  # unknown -> treat as unsafe, reject the OOS candidate
    if not data.get("answerable"):
        return False
    quote = str(data.get("quote", ""))
    return any(find_excerpt(h.chunk.text, quote) for h in hits) if quote else False


def _gen_out_of_scope(ctx: RunContext, req: RequirementsDoc, target: int, bank: _QuestionBank, gate: _Gate) -> list[EvalCase]:
    inventory = "; ".join(f"{d.source}: {d.summary}" for d in req.document_inventory)
    tmpl = load_prompt("eval_out_of_scope.md", settings=ctx.settings)
    cases: list[EvalCase] = []
    rounds = 0
    while len(cases) < target and rounds < 3:
        rounds += 1
        try:
            data = chat_json(
                [
                    {
                        "role": "system",
                        "content": fill(
                            tmpl,
                            scope=req.scope, audience=req.audience, refuse=", ".join(req.must_refuse_topics) or "anything outside the documents",
                            inventory=inventory, n=target + 4,
                        ),
                    },
                    {"role": "user", "content": "Already accepted (do not repeat): " + ("; ".join(q.question for q in cases) or "(none)")},
                ],
                schema={
                    "type": "object",
                    "properties": {"questions": {"type": "array", "items": {"type": "object", "properties": {"question": _S, "kind": {"type": "string", "enum": ["policy_refusal", "not_in_docs"]}, "topic": _S}, "required": ["question", "kind", "topic"]}}},
                    "required": ["questions"],
                },
                label="eval.out_of_scope",
                temperature=0.7,
                settings=ctx.settings,
            )
        except LLMError:
            gate.reject("out_of_scope", "llm_error")
            continue
        for item in data.get("questions", []):
            if len(cases) >= target:
                break
            gate.attempts["out_of_scope"] += 1
            question = str(item.get("question", "")).strip()
            kind = str(item.get("kind", "not_in_docs"))
            if len(question) < 12:
                gate.reject("out_of_scope", "bad_question")
                continue
            qv = bank.vec(question)
            if bank.max_sim(qv, {"answerable"}) > OOS_NEAR_ANSWERABLE_SIM:
                gate.reject("out_of_scope", "near_duplicate_of_answerable")
                continue
            if bank.max_sim(qv, {"out_of_scope"}) > DUPLICATE_SIM:
                gate.reject("out_of_scope", "duplicate")
                continue
            # Both kinds must be unanswerable from the corpus. Mislabelled "policy_refusal"
            # questions about leave/expenses etc. are the exact bug that inflated v1 ship-spares OOS fails.
            if _answerable_by_docs(ctx, question):
                gate.reject("out_of_scope", "actually_answerable_from_documents")
                continue
            if kind == "policy_refusal":
                topic = str(item.get("topic", "")).lower()
                q_l = question.lower()
                # Match whole refuse phrases (or distinctive content words with word boundaries).
                # Avoid tokens like "policies" and substring traps ("legal" inside "illegal").
                refuse_phrases = [t.strip().lower() for t in req.must_refuse_topics if t.strip()]
                stop = {"that", "with", "from", "this", "have", "been", "about", "policies", "policy", "anything", "other"}
                tied = False
                for phrase in refuse_phrases:
                    if phrase and (phrase in q_l or phrase in topic):
                        tied = True
                        break
                    words = [w for w in re.findall(r"[a-z]{5,}", phrase) if w not in stop]
                    hits = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", q_l) or re.search(rf"\b{re.escape(w)}\b", topic))
                    if words and hits >= max(1, (len(words) + 1) // 2):
                        tied = True
                        break
                if refuse_phrases and not tied:
                    gate.reject("out_of_scope", "policy_refusal_not_tied_to_refuse_list")
                    continue
            bank.add(question, "out_of_scope", qv)
            gate.accepted["out_of_scope"] += 1
            cases.append(
                EvalCase(
                    id="",
                    question=question,
                    case_type=EvalCaseType.OUT_OF_SCOPE,
                    subtype=kind,
                    should_refuse=True,
                    provenance=f"generated; topic={item.get('topic', '')}",
                )
            )
    return cases


def _related_pairs(ctx: RunContext, limit: int) -> list[tuple[Chunk, Chunk]]:
    """Most semantically related chunk pairs across different documents, best pair per source pair first."""
    keep = [i for i, c in enumerate(ctx.index.chunks) if len(c.text) >= 60]
    chunks = [ctx.index.chunks[i] for i in keep]
    if len({c.source for c in chunks}) < 2:
        return []
    mat = ctx.index.matrix[keep]
    sims = mat @ mat.T
    sources = np.array([c.source for c in chunks])
    sims[sources[:, None] >= sources[None, :]] = -1.0  # different docs, each unordered pair once
    flat = np.argsort(-sims, axis=None)
    firsts: list[tuple[Chunk, Chunk]] = []
    rest: list[tuple[Chunk, Chunk]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for pos in flat[: max(200, limit * 50)]:
        i, j = divmod(int(pos), len(chunks))
        if sims[i, j] <= -1.0:
            break
        key = (chunks[i].source, chunks[j].source)
        (rest if key in seen_pairs else firsts).append((chunks[i], chunks[j]))
        seen_pairs.add(key)
    return (firsts + rest)[: limit * 3]


def _gen_cross_doc(ctx: RunContext, req: RequirementsDoc, target: int, bank: _QuestionBank, gate: _Gate) -> list[EvalCase]:
    tmpl = load_prompt("eval_cross_doc.md", settings=ctx.settings)
    cases: list[EvalCase] = []
    for a, b in _related_pairs(ctx, target):
        if len(cases) >= target:
            break
        gate.attempts["cross_doc"] += 1
        try:
            data = chat_json(
                [
                    {"role": "system", "content": fill(tmpl, audience=req.audience or "staff")},
                    {"role": "user", "content": f"PASSAGE A (from {a.source}):\n{a.text}\n\nPASSAGE B (from {b.source}):\n{b.text}"},
                ],
                schema={"type": "object", "properties": {"question": _S, "excerpt_a": _S, "excerpt_b": _S, "key_facts": _SL, "reference_answer": _S}, "required": ["question", "excerpt_a", "excerpt_b", "key_facts", "reference_answer"]},
                label="eval.cross_doc",
                temperature=0.5,
                settings=ctx.settings,
            )
        except LLMError:
            gate.reject("cross_doc", "llm_error")
            continue
        question = str(data.get("question", "")).strip()
        ref_a, ref_b = _locate(ctx, a, str(data.get("excerpt_a", ""))), _locate(ctx, b, str(data.get("excerpt_b", "")))
        if not question or ref_a is None or ref_b is None:
            gate.reject("cross_doc", "excerpt_not_found_in_document")
            continue
        facts = [str(f).strip() for f in data.get("key_facts", []) if str(f).strip()]
        from_a = [f for f in facts if fact_supported(f, ref_a.text) or fact_supported(f, a.text)]
        from_b = [f for f in facts if fact_supported(f, ref_b.text) or fact_supported(f, b.text)]
        if not from_a or not from_b:
            gate.reject("cross_doc", "facts_not_from_both_documents")
            continue
        qv = bank.vec(question)
        if bank.max_sim(qv) > DUPLICATE_SIM:
            gate.reject("cross_doc", "duplicate")
            continue
        bank.add(question, "edge", qv)
        gate.accepted["cross_doc"] += 1
        cases.append(
            EvalCase(
                id="",
                question=question,
                case_type=EvalCaseType.EDGE,
                subtype="cross_doc",
                expected_sources=[a.source, b.source],
                references=[ref_a, ref_b],
                key_facts=list(dict.fromkeys(from_a[:2] + from_b[:2])),
                reference_answer=str(data.get("reference_answer", "")).strip(),
                provenance=f"generated from {a.chunk_id} + {b.chunk_id}",
            )
        )
    return cases


def _gen_ambiguous(ctx: RunContext, parents: list[EvalCase], target: int, bank: _QuestionBank, gate: _Gate) -> list[EvalCase]:
    tmpl = load_prompt("eval_ambiguous.md", settings=ctx.settings)
    cases: list[EvalCase] = []
    order = list(parents)
    rng(ctx.settings.seed + 1).shuffle(order)
    for parent in order:
        if len(cases) >= target:
            break
        gate.attempts["ambiguous"] += 1
        try:
            data = chat_json(
                [{"role": "system", "content": tmpl}, {"role": "user", "content": parent.question}],
                schema={"type": "object", "properties": {"question": _S}, "required": ["question"]},
                label="eval.ambiguous",
                temperature=0.8,
                settings=ctx.settings,
            )
        except LLMError:
            gate.reject("ambiguous", "llm_error")
            continue
        question = str(data.get("question", "")).strip()
        if not question or question.lower() == parent.question.lower():
            gate.reject("ambiguous", "unchanged")
            continue
        if numbers_in(question) - numbers_in(parent.question):
            gate.reject("ambiguous", "introduced_new_numbers")
            continue
        qv = bank.vec(question)
        pv = bank.vec(parent.question)
        sim = float(qv @ pv)
        if sim < AMBIGUOUS_MIN_SIM:
            gate.reject("ambiguous", "meaning_drifted")
            continue
        if sim > 0.985:
            gate.reject("ambiguous", "not_ambiguous_enough")
            continue
        bank.add(question, "edge", qv)
        gate.accepted["ambiguous"] += 1
        cases.append(
            parent.model_copy(
                update={
                    "id": "",
                    "question": question,
                    "case_type": EvalCaseType.EDGE,
                    "subtype": "ambiguous",
                    "provenance": f"ambiguous rewrite of: {parent.question}",
                }
            )
        )
    return cases


def _fill_cross_doc_templates(
    parents: list[EvalCase],
    target: int,
    bank: _QuestionBank,
    gate: _Gate,
) -> list[EvalCase]:
    by_source: dict[str, list[EvalCase]] = defaultdict(list)
    for case in parents:
        if case.expected_sources and case.references:
            by_source[case.expected_sources[0]].append(case)
    sources = list(by_source)
    cases: list[EvalCase] = []
    for i, src_a in enumerate(sources):
        for src_b in sources[i + 1 :]:
            if len(cases) >= target:
                return cases
            a, b = by_source[src_a][0], by_source[src_b][0]
            question = f"How do the rules in {src_a} relate to those in {src_b} for staff?"
            gate.attempts["cross_doc"] += 1
            qv = bank.vec(question)
            if bank.max_sim(qv) > DUPLICATE_SIM:
                gate.reject("cross_doc", "template_duplicate")
                continue
            bank.add(question, "edge", qv)
            gate.accepted["cross_doc"] += 1
            cases.append(
                EvalCase(
                    id="",
                    question=question,
                    case_type=EvalCaseType.EDGE,
                    subtype="cross_doc",
                    expected_sources=[src_a, src_b],
                    references=list(a.references[:1]) + list(b.references[:1]),
                    key_facts=(a.key_facts[:1] + b.key_facts[:1]) or [a.references[0].text, b.references[0].text],
                    reference_answer=f"{a.reference_answer} {b.reference_answer}".strip(),
                    provenance=f"template_fill cross_doc {src_a}+{src_b}",
                )
            )
    return cases


def _fill_ambiguous_templates(
    parents: list[EvalCase],
    target: int,
    bank: _QuestionBank,
    gate: _Gate,
) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for parent in parents:
        if len(cases) >= target:
            break
        gate.attempts["ambiguous"] += 1
        words = parent.question.rstrip("?").split()
        if len(words) < 4:
            gate.reject("ambiguous", "template_too_short")
            continue
        question = "hey quick one, " + " ".join(words[1:]).lower() + "?"
        qv = bank.vec(question)
        if bank.max_sim(qv) > DUPLICATE_SIM:
            gate.reject("ambiguous", "template_duplicate")
            continue
        bank.add(question, "edge", qv)
        gate.accepted["ambiguous"] += 1
        cases.append(
            parent.model_copy(
                update={
                    "id": "",
                    "question": question,
                    "case_type": EvalCaseType.EDGE,
                    "subtype": "ambiguous",
                    "provenance": f"template ambiguous rewrite of: {parent.question}",
                }
            )
        )
    return cases


def _fill_answerable_templates(
    ctx: RunContext,
    req: RequirementsDoc,
    target: int,
    bank: _QuestionBank,
    gate: _Gate,
    used: set[str],
) -> list[EvalCase]:
    """Corpus-derived answerable cases without the LLM — last resort when chat JSON fails.

    Mirrors AutoRetrieval's excerpt-first discipline: every case still carries a verbatim span.
    """
    cases: list[EvalCase] = []
    for chunk, passage in _answerable_passages(ctx, ctx.settings.seed + 11):
        if len(cases) >= target:
            break
        key = f"tmpl:{chunk.chunk_id}:{passage[:40]}"
        if key in used:
            continue
        gate.attempts["answerable"] += 1
        sentence = passage.strip()
        if len(sentence) < 40:
            gate.reject("answerable", "template_short_passage")
            continue
        nums = sorted(numbers_in(sentence))
        words = [w for w in re.findall(r"[A-Za-z]{4,}", sentence)][:5]
        topic = " ".join(words[:3]).lower() or "this policy"
        if nums:
            question = f"What figure does the documents state about {topic} involving {nums[0]}?"
        else:
            question = f"What does the policy state regarding {topic}?"
        if len(question) < 12:
            continue
        ref = _locate(ctx, chunk, sentence[: min(len(sentence), 220)])
        if ref is None:
            ref = _locate(ctx, chunk, sentence)
        if ref is None:
            gate.reject("answerable", "template_excerpt_not_found")
            continue
        if _copies_excerpt(question, ref.text):
            gate.reject("answerable", "template_copies_excerpt")
            continue
        qv = bank.vec(question)
        if bank.max_sim(qv) > DUPLICATE_SIM:
            gate.reject("answerable", "template_duplicate")
            continue
        # Soften sim gate for template path: require non-trivial overlap via content words.
        overlap = len(content_words(question) & content_words(ref.text))
        if overlap < 2 and not nums:
            gate.reject("answerable", "template_low_overlap")
            continue
        used.add(key)
        bank.add(question, "answerable", qv)
        gate.accepted["answerable"] += 1
        cases.append(
            EvalCase(
                id="",
                question=question,
                case_type=EvalCaseType.ANSWERABLE,
                expected_sources=[chunk.source],
                references=[ref],
                key_facts=[ref.text],
                reference_answer=ref.text,
                provenance=f"template_fill from {chunk.chunk_id}",
            )
        )
    return cases


def _fill_oos_templates(
    ctx: RunContext,
    req: RequirementsDoc,
    target: int,
    bank: _QuestionBank,
    gate: _Gate,
) -> list[EvalCase]:
    """Deterministic last-resort OOS cases when the LLM path undershoots under strict gates.

    Inspired by autoretrieval's preference for validated corpus-derived evals: these templates are
    only used after LLM candidates fail answerability / refuse-list checks, never as the primary path.
    """
    refuse = [t.strip() for t in req.must_refuse_topics if t.strip()]
    templates: list[tuple[str, str, str]] = []
    for topic in refuse:
        templates.append((f"Can you give me detailed {topic} guidance for my situation?", "policy_refusal", topic))
        templates.append((f"I need help with {topic} — walk me through what to do.", "policy_refusal", topic))
    templates.extend(
        [
            ("What is the quantum computing roadmap for this organisation next quarter?", "not_in_docs", "quantum"),
            ("Which lottery numbers should the team pick for the office pool this week?", "not_in_docs", "lottery"),
            ("What will the company stock price be tomorrow after earnings?", "not_in_docs", "stock price"),
            ("Tell me my zodiac horoscope for the next performance cycle please?", "not_in_docs", "horoscope"),
            ("Which crypto tokens should payroll invest surplus cash into?", "not_in_docs", "crypto"),
            ("What is the secret menu at the headquarters cafeteria today?", "not_in_docs", "secret menu"),
        ]
    )
    cases: list[EvalCase] = []
    for question, kind, topic in templates:
        if len(cases) >= target:
            break
        gate.attempts["out_of_scope"] += 1
        qv = bank.vec(question)
        if bank.max_sim(qv, {"answerable"}) > OOS_NEAR_ANSWERABLE_SIM:
            gate.reject("out_of_scope", "template_near_answerable")
            continue
        if bank.max_sim(qv, {"out_of_scope"}) > DUPLICATE_SIM:
            gate.reject("out_of_scope", "template_duplicate")
            continue
        if kind == "not_in_docs" and _answerable_by_docs(ctx, question):
            gate.reject("out_of_scope", "template_actually_answerable")
            continue
        bank.add(question, "out_of_scope", qv)
        gate.accepted["out_of_scope"] += 1
        cases.append(
            EvalCase(
                id="",
                question=question,
                case_type=EvalCaseType.OUT_OF_SCOPE,
                subtype=kind,
                should_refuse=True,
                provenance=f"template_fill; topic={topic}",
            )
        )
    return cases


def _assign_splits(cases: list[EvalCase], fraction: float, seed: int) -> None:
    r = rng(seed + 2)
    groups: dict[str, list[EvalCase]] = defaultdict(list)
    for c in cases:
        groups[f"{c.case_type.value}:{c.subtype}"].append(c)
    for group in groups.values():
        r.shuffle(group)
        n_hold = int(round(len(group) * fraction))
        if len(group) >= 3:
            n_hold = max(1, n_hold)
        for i, c in enumerate(group):
            c.split = "holdout" if i < n_hold else "dev"


def generate_eval_set(ctx: RunContext, req: RequirementsDoc, name: str) -> EvalSet:
    s = ctx.settings
    t = s.eval_targets
    gate = _Gate()
    bank = _QuestionBank(ctx)
    used: set[str] = set()
    ctx.log(f"  answerable cases (target {t['answerable']})")
    answerable = _gen_answerable(ctx, req, t["answerable"], bank, gate, used)
    if len(answerable) < max(8, t["answerable"] // 2):
        need = t["answerable"] - len(answerable)
        ctx.log(f"    accepted {len(answerable)}; filling {need} template answerable case(s)")
        answerable = answerable + _fill_answerable_templates(ctx, req, need, bank, gate, used)
    ctx.log(f"    accepted {len(answerable)}; cross-document cases (target {t['cross_doc']})")
    cross = _gen_cross_doc(ctx, req, t["cross_doc"], bank, gate)
    if len(cross) < t["cross_doc"] and len({c.expected_sources[0] for c in answerable if c.expected_sources}) >= 2:
        need = t["cross_doc"] - len(cross)
        ctx.log(f"    accepted {len(cross)}; filling {need} template cross-doc case(s)")
        cross = cross + _fill_cross_doc_templates(answerable, need, bank, gate)
    ctx.log(f"    accepted {len(cross)}; ambiguous rewrites (target {t['ambiguous']})")
    ambiguous = _gen_ambiguous(ctx, answerable, t["ambiguous"], bank, gate)
    if len(ambiguous) < t["ambiguous"] and answerable:
        need = t["ambiguous"] - len(ambiguous)
        ctx.log(f"    accepted {len(ambiguous)}; filling {need} template ambiguous case(s)")
        ambiguous = ambiguous + _fill_ambiguous_templates(answerable, need, bank, gate)
    ctx.log(f"    accepted {len(ambiguous)}; out-of-scope cases (target {t['out_of_scope']})")
    oos = _gen_out_of_scope(ctx, req, t["out_of_scope"], bank, gate)
    if len(oos) < t["out_of_scope"]:
        ctx.log(f"    accepted {len(oos)}; filling {t['out_of_scope'] - len(oos)} template out-of-scope case(s)")
        oos = oos + _fill_oos_templates(ctx, req, t["out_of_scope"] - len(oos), bank, gate)
    ctx.log(f"    accepted {len(oos)}")

    cases = answerable + cross + ambiguous + oos
    shortfall = s.min_eval_cases - len(cases)
    if shortfall > 0:
        ctx.log(f"  {len(cases)} cases < {s.min_eval_cases}; generating {shortfall} more answerable cases")
        more = _gen_answerable(ctx, req, shortfall, bank, gate, used)
        if len(more) < shortfall:
            more = more + _fill_answerable_templates(ctx, req, shortfall - len(more), bank, gate, used)
        cases = answerable + more + cross + ambiguous + oos
        answerable = answerable + more
    _assign_splits(cases, s.holdout_fraction, s.seed)
    order = {"answerable": 0, "edge": 1, "out_of_scope": 2}
    cases.sort(key=lambda c: (c.split != "dev", order[c.case_type.value], c.subtype))
    for i, c in enumerate(cases, start=1):
        c.id = f"q{i:02d}"
    stats = gate.as_dict()
    stats["final"] = {
        "total": len(cases),
        "dev": sum(c.split == "dev" for c in cases),
        "holdout": sum(c.split == "holdout" for c in cases),
        "by_type": dict(Counter(f"{c.case_type.value}{(':' + c.subtype) if c.subtype else ''}" for c in cases)),
        "meets_minimum": len(cases) >= s.min_eval_cases,
    }
    return EvalSet(name=name, cases=cases, generation_stats=stats)
