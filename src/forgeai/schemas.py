"""Declarative schemas for every artifact the factory produces."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- requirements


class DocSummary(BaseModel):
    source: str
    kind: str
    chars: int
    summary: str = ""


class GroundabilityFinding(BaseModel):
    topic: str
    status: Literal["supported", "partial", "unsupported", "needs_live_data"]
    evidence: list[dict[str, str]] = Field(default_factory=list)
    reason: str = ""

    @property
    def severity(self) -> str:
        return {"supported": "ok", "partial": "warning"}.get(self.status, "blocking")


class GroundabilityGap(BaseModel):
    topic: str
    reason: str
    severity: Literal["blocking", "warning"] = "blocking"


class RequirementsDoc(BaseModel):
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    document_inventory: list[DocSummary] = Field(default_factory=list)
    clarifying_qa: list[dict[str, Any]] = Field(default_factory=list)
    groundability: list[GroundabilityFinding] = Field(default_factory=list)
    groundability_gaps: list[GroundabilityGap] = Field(default_factory=list)
    recommended_tools: list[str] = Field(default_factory=list)
    tool_rationale: dict[str, str] = Field(default_factory=dict)
    approved_by_human: bool = False
    created_at: str = Field(default_factory=utc_now)


# --------------------------------------------------------------------------- agent definition


class RetrievalConfig(BaseModel):
    chunk_strategy: Literal["paragraph", "sentence", "fixed"] = "paragraph"
    chunk_size: int = 700
    chunk_overlap: int = 100
    top_k: int = 5
    search_type: Literal["hybrid", "vector", "bm25"] = "hybrid"
    min_similarity: float = 0.2


class PipelineConfig(BaseModel):
    query_rewrite: bool = False
    answer_validation: bool = False
    validation_threshold: float = 0.5


class JsonField(BaseModel):
    name: str
    type: Literal["string", "number", "integer", "boolean"] = "string"
    description: str = ""


class OutputContract(BaseModel):
    format: Literal["markdown", "json"] = "markdown"
    require_citations: bool = True
    refusal_message: str = "I can't answer that from the documents I have access to."
    max_words: int = 200
    json_fields: list[JsonField] = Field(default_factory=list)


class AgentDefinition(BaseModel):
    name: str
    version: str = "1.0.0"
    archetype: Literal["rag_qa", "rag_with_tools", "structured_lookup"] = "rag_qa"
    description: str = ""
    system_prompt: str
    optimizer_rules: list[str] = Field(default_factory=list)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    tools: list[str] = Field(default_factory=list)
    tool_rationale: dict[str, str] = Field(default_factory=dict)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    documents: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)

    def full_prompt(self) -> str:
        if not self.optimizer_rules:
            return self.system_prompt
        rules = "\n".join(f"- {r}" for r in self.optimizer_rules)
        return f"{self.system_prompt}\n\nADDITIONAL RULES (learned from evaluation):\n{rules}"


# --------------------------------------------------------------------------- evals


class EvalCaseType(str, Enum):
    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    EDGE = "edge"


class Reference(BaseModel):
    source: str
    start: int
    end: int
    text: str


class EvalCase(BaseModel):
    id: str
    question: str
    case_type: EvalCaseType
    subtype: str = ""  # cross_doc | ambiguous | policy_refusal | not_in_docs
    expected_sources: list[str] = Field(default_factory=list)
    references: list[Reference] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    should_refuse: bool = False
    split: Literal["dev", "holdout"] = "dev"
    provenance: str = ""


class EvalSet(BaseModel):
    name: str
    cases: list[EvalCase]
    generation_stats: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)

    def split(self, name: str) -> list[EvalCase]:
        return [c for c in self.cases if c.split == name]


# --------------------------------------------------------------------------- runtime


class AnswerTrace(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[str] = Field(default_factory=list)
    data: dict[str, Any] | None = None
    rewritten_query: str | None = None
    retrieved: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    validator: dict[str, Any] | None = None
    contract_errors: list[str] = Field(default_factory=list)
    seconds: float = 0.0


# --------------------------------------------------------------------------- judging


class FailureCategory(str, Enum):
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"
    TOOL_MISS = "tool_miss"


Verdict = Literal["perfect", "acceptable", "missing", "incorrect"]


class CaseJudgement(BaseModel):
    case_id: str
    split: str
    case_type: str
    subtype: str = ""
    question: str
    verdict: Verdict
    passed: bool
    failure_category: FailureCategory | None = None
    failure_detail: str = ""
    facts_hit: int = 0
    facts_total: int = 0
    span_recall: float | None = None
    context_has_facts: bool | None = None
    unsupported_numbers: list[str] = Field(default_factory=list)
    judge_mode: str = "deterministic"
    judge_agreement: bool | None = None
    rationale: str = ""
    answer: str = ""
    refused: bool = False
    retrieved_sources: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    contract_errors: list[str] = Field(default_factory=list)


class Metrics(BaseModel):
    total: int = 0
    perfect: int = 0
    acceptable: int = 0
    missing: int = 0
    incorrect: int = 0
    pass_rate: float = 0.0
    crag_score: float = 0.0

    @classmethod
    def from_judgements(cls, judgements: list[CaseJudgement]) -> "Metrics":
        total = len(judgements)
        counts = {v: sum(1 for j in judgements if j.verdict == v) for v in ("perfect", "acceptable", "missing", "incorrect")}
        if not total:
            return cls()
        accuracy = (counts["perfect"] + counts["acceptable"]) / total
        return cls(
            total=total,
            **counts,
            pass_rate=round(accuracy, 4),
            crag_score=round(accuracy - counts["incorrect"] / total, 4),
        )


class Scorecard(BaseModel):
    iteration: int
    label: str = ""
    dev: Metrics
    holdout: Metrics
    overall: Metrics
    by_type: dict[str, Metrics] = Field(default_factory=dict)
    by_failure: dict[str, int] = Field(default_factory=dict)
    dev_failures: dict[str, int] = Field(default_factory=dict)
    judgements: list[CaseJudgement] = Field(default_factory=list)
    usage: dict[str, float] = Field(default_factory=dict)


class OptimizationChange(BaseModel):
    iteration: int
    fix_type: str
    target_category: str
    what_changed: str
    why: str
    failures_addressed: list[str] = Field(default_factory=list)
    dev_before: Metrics
    dev_after: Metrics | None = None
    holdout_before: Metrics
    holdout_after: Metrics | None = None
    decision: Literal["keep", "discard", "pending"] = "pending"
    diff: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, float] = Field(default_factory=dict)


class TournamentEntry(BaseModel):
    style: str
    system_prompt: str
    metrics: Metrics
    winner: bool = False


class JudgeSelfTest(BaseModel):
    total: int
    correct: int
    details: list[dict[str, Any]] = Field(default_factory=list)


class FactoryReport(BaseModel):
    agent_name: str
    final_dev: Metrics
    final_holdout: Metrics
    final_overall: Metrics
    baseline_overall: Metrics
    iterations_run: int
    stop_reason: str
    remaining_failures: list[dict[str, str]] = Field(default_factory=list)
    honesty_note: str = ""
    trust_checks: list[dict[str, str]] = Field(default_factory=list)
    scorecards: list[Scorecard] = Field(default_factory=list)
    changes: list[OptimizationChange] = Field(default_factory=list)
    tournament: list[TournamentEntry] = Field(default_factory=list)
    judge_self_test: JudgeSelfTest | None = None
    eval_stats: dict[str, Any] = Field(default_factory=dict)
    budget: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)
