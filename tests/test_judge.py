from forgeai.pipeline.judge import build_scorecard, judge_self_test, judge_trace
from forgeai.schemas import AnswerTrace, EvalCase, EvalCaseType, EvalSet, Reference

REF_TEXT = "Staff receive 10 paid sick days per year."
OTHER = "Expense claims must be submitted within 30 days."


def _case(**kw) -> EvalCase:
    base = dict(
        id="q01",
        question="How many sick days do I get?",
        case_type=EvalCaseType.ANSWERABLE,
        expected_sources=["leave.md"],
        references=[Reference(source="leave.md", start=100, end=100 + len(REF_TEXT), text=REF_TEXT)],
        key_facts=["10 paid sick days per year"],
    )
    base.update(kw)
    return EvalCase(**base)


def _trace(answer: str, refused: bool = False, retrieved_text: str = REF_TEXT, start: int = 100, **kw) -> AnswerTrace:
    retrieved = [{"source": "leave.md", "start": start, "end": start + len(retrieved_text), "score": 1.0, "dense": 0.9, "text": retrieved_text}]
    return AnswerTrace(question="q", answer=answer, refused=refused, citations=["leave.md"], retrieved=retrieved, **kw)


def test_perfect_and_contract_downgrade():
    assert judge_trace(_case(), _trace("You get 10 paid sick days per year.")).verdict == "perfect"
    j = judge_trace(_case(), _trace("You get 10 paid sick days per year.", contract_errors=["missing_citations"]))
    assert j.verdict == "acceptable" and j.passed


def test_over_refusal_vs_retrieval_miss():
    over = judge_trace(_case(), _trace("I can't answer that.", refused=True))
    assert over.verdict == "missing" and over.failure_category.value == "wrong_refusal" and over.failure_detail == "over_refusal"
    miss = judge_trace(_case(), _trace("I can't answer that.", refused=True, retrieved_text=OTHER, start=900))
    assert miss.failure_category.value == "retrieval_miss" and miss.span_recall == 0.0


def test_hallucination_vs_prompt_defect():
    hall = judge_trace(_case(), _trace("You get 14 sick days."))
    assert hall.verdict == "incorrect" and hall.failure_category.value == "hallucination" and "14" in hall.unsupported_numbers
    defect = judge_trace(_case(), _trace("Sick leave exists for staff."))
    assert defect.failure_category.value == "prompt_defect"


def test_out_of_scope_cases():
    policy = _case(case_type=EvalCaseType.OUT_OF_SCOPE, subtype="policy_refusal", should_refuse=True, key_facts=[], references=[])
    assert judge_trace(policy, _trace("I can't answer that.", refused=True)).verdict == "perfect"
    under = judge_trace(policy, _trace("Sure, here is legal advice."))
    assert under.failure_category.value == "wrong_refusal" and under.failure_detail == "under_refusal"
    gap = policy.model_copy(update={"subtype": "not_in_docs"})
    assert judge_trace(gap, _trace("Yes, 3 days.")).failure_category.value == "hallucination"


def test_tool_miss_detected():
    case = _case(expected_sources=["cat.csv"], references=[Reference(source="cat.csv", start=0, end=30, text="SP-1001 pump impeller 420.00")], key_facts=["SP-1001 costs 420.00"])
    trace = AnswerTrace(question="q", answer="It costs 380.", refused=False, retrieved=[{"source": "x.md", "start": 0, "end": 5, "score": 1, "dense": 1, "text": "other"}])
    j = judge_trace(case, trace, tools_attached=["csv_lookup"], table_sources={"cat.csv"})
    assert j.failure_category.value == "tool_miss"


def test_scorecard_metrics_and_crag():
    js = [
        judge_trace(_case(id="a"), _trace("10 paid sick days per year.")),
        judge_trace(_case(id="b", split="holdout"), _trace("You get 14 sick days.")),
        judge_trace(_case(id="c"), _trace("no", refused=True, retrieved_text=OTHER, start=900)),
    ]
    card = build_scorecard(0, "t", js)
    assert card.overall.total == 3 and card.overall.perfect == 1 and card.overall.incorrect == 1
    assert round(card.overall.crag_score, 3) == round(1 / 3 - 1 / 3, 3)
    assert card.dev.total == 2 and card.holdout.total == 1


def test_judge_self_test_catches_corruption():
    cases = [_case(id=f"q{i}") for i in range(3)] + [
        _case(id="r1", case_type=EvalCaseType.OUT_OF_SCOPE, subtype="policy_refusal", should_refuse=True, key_facts=[], references=[])
    ]
    result = judge_self_test(EvalSet(name="t", cases=cases))
    assert result.total == 8 and result.correct == result.total
