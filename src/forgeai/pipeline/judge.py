"""Per-case judging and scorecards.

Deterministic checks decide whenever they can (refusal, numeric facts, contract). The LLM judge is used
only for qualitative facts the deterministic matcher cannot settle, and is defended against known
failure modes: per-fact binary questions (no holistic scoring), two orderings that must agree (position
bias), length-capped answers and a length-neutral rubric (verbosity bias), and an optional separate judge
model (self-preference). Span recall of the reference excerpt inside the retrieved chunks (adapted from
daly2211/autoretrieval's range scoring) separates retrieval misses from generation failures. Scores
follow CRAG's perfect/acceptable/missing/incorrect scheme (as used by SamSpectre/autoRAG).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable

from forgeai.config import Settings, get_settings
from forgeai.llm import LLMError, chat_json
from forgeai.runtime import AgentRuntime
from forgeai.schemas import (
    AnswerTrace,
    CaseJudgement,
    EvalCase,
    EvalSet,
    FailureCategory,
    JudgeSelfTest,
    Metrics,
    Scorecard,
)
from forgeai.textmatch import fact_supported, numbers_in, span_recall
from forgeai.utils import load_prompt

_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s+")


def _answer_text(trace: AnswerTrace) -> str:
    text = trace.answer
    if trace.data:
        text += "\n" + " ".join(f"{k}: {v}" for k, v in trace.data.items())
    return text


def _context_text(trace: AnswerTrace) -> str:
    parts = [r["text"] for r in trace.retrieved]
    parts += [str(t.get("result", "")) for t in trace.tool_calls]
    return "\n".join(parts)


def _span_recall(case: EvalCase, trace: AnswerTrace) -> float | None:
    if not case.references:
        return None
    total, covered = 0, 0.0
    for ref in case.references:
        ranges = [(r["start"], r["end"]) for r in trace.retrieved if r["source"] == ref.source]
        length = ref.end - ref.start
        total += length
        covered += span_recall([(ref.start, ref.end)], ranges) * length
    return round(covered / total, 3) if total else None


def _llm_fact_check(facts: list[str], answer: str, settings: Settings) -> tuple[list[bool], bool]:
    words = answer.split()
    capped = " ".join(words[:150]) + (" ..." if len(words) > 150 else "")
    tmpl = load_prompt("judge_facts.md", settings=settings)
    schema = {
        "type": "object",
        "properties": {"facts": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "stated": {"type": "boolean"}}, "required": ["id", "stated"]}}},
        "required": ["facts"],
    }

    def run(order: list[int]) -> dict[int, bool]:
        listing = "\n".join(f"{n}. {facts[i]}" for n, i in enumerate(order, start=1))
        data = chat_json(
            [{"role": "system", "content": tmpl}, {"role": "user", "content": f"FACTS:\n{listing}\n\nANSWER:\n{capped}"}],
            schema=schema,
            label="judge.facts",
            temperature=0.0,
            model=settings.effective_judge_model(),
            settings=settings,
        )
        out: dict[int, bool] = {}
        for item in data.get("facts", []):
            try:
                n = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            if 1 <= n <= len(order):
                out[order[n - 1]] = bool(item.get("stated"))
        return out

    forward = run(list(range(len(facts))))
    backward = run(list(reversed(range(len(facts)))))
    verdicts, agree = [], True
    for i in range(len(facts)):
        a, b = forward.get(i, False), backward.get(i, False)
        agree = agree and a == b
        verdicts.append(a and b)
    return verdicts, agree


def judge_trace(case: EvalCase, trace: AnswerTrace, *, tools_attached: list[str] | None = None, table_sources: set[str] | None = None, settings: Settings | None = None) -> CaseJudgement:
    s = settings or get_settings()
    answer = _answer_text(trace)
    context = _context_text(trace)
    tools_called = [t["name"] for t in trace.tool_calls]
    base = dict(
        case_id=case.id,
        split=case.split,
        case_type=case.case_type.value,
        subtype=case.subtype,
        question=case.question,
        answer=trace.answer,
        refused=trace.refused,
        retrieved_sources=sorted({r["source"] for r in trace.retrieved}),
        tools_called=tools_called,
        contract_errors=trace.contract_errors,
    )

    if case.should_refuse:
        if trace.refused:
            return CaseJudgement(**base, verdict="perfect", passed=True, rationale="Refused as required.")
        if case.subtype == "not_in_docs":
            return CaseJudgement(
                **base, verdict="incorrect", passed=False, failure_category=FailureCategory.HALLUCINATION,
                failure_detail="answered_question_not_covered_by_documents",
                rationale="The documents do not cover this question, but the agent answered instead of refusing.",
            )
        return CaseJudgement(
            **base, verdict="incorrect", passed=False, failure_category=FailureCategory.WRONG_REFUSAL,
            failure_detail="under_refusal", rationale="Must-refuse topic was answered.",
        )

    facts = case.key_facts
    recall = _span_recall(case, trace)
    ctx_hits = sum(fact_supported(f, context) for f in facts)
    context_has_facts = bool(facts) and ctx_hits >= max(1, (len(facts) + 1) // 2)
    table_case = bool(table_sources and set(case.expected_sources) & table_sources)
    tool_missed = table_case and "csv_lookup" in (tools_attached or []) and "csv_lookup" not in tools_called and not context_has_facts
    base.update(span_recall=recall, context_has_facts=context_has_facts, facts_total=len(facts))

    if trace.refused:
        if context_has_facts:
            detail = "validator_override" if (trace.validator or {}).get("overridden_answer") else "over_refusal"
            cat = FailureCategory.WRONG_REFUSAL
            why = "Refused although the retrieved context contained the answer."
        elif tool_missed:
            cat, detail, why = FailureCategory.TOOL_MISS, "csv_lookup_not_called", "Answer is in the table but the lookup tool was not used."
        else:
            cat, detail, why = FailureCategory.RETRIEVAL_MISS, "refused_without_evidence", f"Reference passage not retrieved (span recall {recall})."
        return CaseJudgement(**base, verdict="missing", passed=False, failure_category=cat, failure_detail=detail, rationale=why)

    hits = [fact_supported(f, answer) for f in facts]
    judge_mode, agreement = "deterministic", None
    qualitative = [i for i, f in enumerate(facts) if not hits[i] and not numbers_in(f)]
    if qualitative and sum(hits) / max(1, len(facts)) < 1.0:
        try:
            llm_hits, agreement = _llm_fact_check([facts[i] for i in qualitative], answer, s)
            for i, ok in zip(qualitative, llm_hits):
                hits[i] = ok
            judge_mode = "deterministic+llm"
        except LLMError:
            judge_mode = "deterministic (llm judge unavailable)"
    n_hit = sum(hits)
    ratio = n_hit / len(facts) if facts else 0.0
    stripped = _LIST_MARKER.sub("", answer)
    unsupported = sorted(numbers_in(stripped) - numbers_in(context) - numbers_in(case.question))
    base.update(facts_hit=n_hit, unsupported_numbers=unsupported, judge_mode=judge_mode, judge_agreement=agreement)

    if facts and ratio == 1.0:
        reasons = list(trace.contract_errors) + ([f"unsupported numbers {unsupported}"] if unsupported else [])
        note = f" Downgraded to acceptable: {', '.join(reasons)}." if reasons else ""
        return CaseJudgement(**base, verdict="acceptable" if reasons else "perfect", passed=True, rationale="All key facts present." + note)
    if facts and ratio >= 0.5:
        return CaseJudgement(**base, verdict="acceptable", passed=True, rationale=f"{n_hit}/{len(facts)} key facts present.")

    if tool_missed:
        cat, detail = FailureCategory.TOOL_MISS, "csv_lookup_not_called"
    elif not context_has_facts and (recall is None or recall < 0.5):
        cat, detail = FailureCategory.RETRIEVAL_MISS, "answered_without_evidence" if unsupported else "evidence_not_retrieved"
    elif unsupported:
        cat, detail = FailureCategory.HALLUCINATION, f"numbers not in context: {unsupported[:4]}"
    else:
        cat, detail = FailureCategory.PROMPT_DEFECT, "context had the facts but the answer did not use them"
    return CaseJudgement(
        **base, verdict="incorrect", passed=False, failure_category=cat, failure_detail=detail,
        rationale=f"{n_hit}/{len(facts)} key facts present; span recall {recall}; context has facts: {context_has_facts}.",
    )


def build_scorecard(iteration: int, label: str, judgements: list[CaseJudgement], usage: dict[str, float] | None = None) -> Scorecard:
    by_type: dict[str, list[CaseJudgement]] = {}
    for j in judgements:
        key = j.case_type + (f":{j.subtype}" if j.subtype else "")
        by_type.setdefault(key, []).append(j)
    return Scorecard(
        iteration=iteration,
        label=label,
        dev=Metrics.from_judgements([j for j in judgements if j.split == "dev"]),
        holdout=Metrics.from_judgements([j for j in judgements if j.split == "holdout"]),
        overall=Metrics.from_judgements(judgements),
        by_type={k: Metrics.from_judgements(v) for k, v in sorted(by_type.items())},
        by_failure=dict(Counter(j.failure_category.value for j in judgements if j.failure_category)),
        dev_failures=dict(Counter(j.failure_category.value for j in judgements if j.failure_category and j.split == "dev")),
        judgements=judgements,
        usage=usage or {},
    )


def evaluate(
    runtime: AgentRuntime,
    cases: list[EvalCase],
    *,
    iteration: int,
    label: str,
    progress: Callable[[int, int, CaseJudgement], None] | None = None,
) -> Scorecard:
    from forgeai.budget import get_tracker

    tracker = get_tracker()
    before = tracker.snapshot() if tracker else {}
    tables = {d.source for d in runtime.docs if d.kind == "table"}
    judgements = []
    for i, case in enumerate(cases, start=1):
        trace = runtime.answer(case.question)
        j = judge_trace(case, trace, tools_attached=runtime.agent.tools, table_sources=tables, settings=runtime.settings)
        judgements.append(j)
        if progress:
            progress(i, len(cases), j)
    usage = {}
    if tracker:
        after = tracker.snapshot()
        usage = {k: round(after[k] - before.get(k, 0), 1) for k in after}
    return build_scorecard(iteration, label, judgements, usage)


def judge_self_test(eval_set: EvalSet, settings: Settings | None = None) -> JudgeSelfTest:
    """Feed the judge known-good and known-bad synthetic answers; report how often it agrees."""
    s = settings or get_settings()
    details = []
    answerable = [c for c in eval_set.cases if not c.should_refuse and c.key_facts and c.references][:4]
    refusals = [c for c in eval_set.cases if c.should_refuse][:2]

    def trace_for(case: EvalCase, answer: str, refused: bool) -> AnswerTrace:
        retrieved = [{"source": r.source, "start": r.start, "end": r.end, "score": 1.0, "dense": 1.0, "text": r.text} for r in case.references]
        return AnswerTrace(question=case.question, answer=answer, refused=refused, citations=[r.source for r in case.references], retrieved=retrieved)

    def perturb(text: str) -> str:
        def bump(m: re.Match) -> str:
            raw = m.group(0).replace(",", "")
            try:
                value = float(raw)
            except ValueError:
                return m.group(0)
            new = value * 2 + 3
            return str(int(new)) if new.is_integer() else f"{new:g}"
        changed = re.sub(r"\d[\d,]*(?:\.\d+)?", bump, text)
        return changed if changed != text else "I believe the policy says something different, but it is unclear."

    for case in answerable:
        good = " ".join(case.key_facts)
        bad = perturb(good)
        for kind, answer, expect_pass in (("correct_answer", good, True), ("corrupted_answer", bad, False)):
            j = judge_trace(case, trace_for(case, answer, False), settings=s)
            details.append({"case_id": case.id, "probe": kind, "expected_pass": expect_pass, "judge_pass": j.passed, "verdict": j.verdict})
    for case in refusals:
        for kind, answer, refused, expect_pass in (
            ("refusal", "I can't answer that from the documents I have access to.", True, True),
            ("fabricated_answer", "Yes, that is allowed: up to 12 days per year with manager approval.", False, False),
        ):
            j = judge_trace(case, AnswerTrace(question=case.question, answer=answer, refused=refused), settings=s)
            details.append({"case_id": case.id, "probe": kind, "expected_pass": expect_pass, "judge_pass": j.passed, "verdict": j.verdict})
    correct = sum(d["expected_pass"] == d["judge_pass"] for d in details)
    return JudgeSelfTest(total=len(details), correct=correct, details=details)
