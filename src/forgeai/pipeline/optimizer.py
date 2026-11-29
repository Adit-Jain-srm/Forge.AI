"""Critic-optimizer loop.

Protocol adapted from SamSpectre/autoRAG `optimizer_program.md` (MIT): one targeted change per
experiment, cheapest changes first, keep only if the score improves, otherwise discard, log every
experiment to results.tsv. ForgeAI-specific: the fix is chosen deterministically from the dominant
failure category on the DEV split; the holdout split is never used for decisions, only reported.
Budget-aware stopping follows tathadn/multi-agent-codegen's bounded revise loop.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable

from forgeai.budget import get_tracker
from forgeai.llm import LLMError, chat_json
from forgeai.pipeline.context import RunContext
from forgeai.pipeline.judge import evaluate
from forgeai.runtime import AgentRuntime
from forgeai.schemas import AgentDefinition, CaseJudgement, EvalSet, OptimizationChange, RequirementsDoc, Scorecard
from forgeai.textmatch import numbers_in
from forgeai.tools import select_tools
from forgeai.utils import fill, load_prompt

MEANINGS = {
    "over_refusal": "it refused questions although the retrieved context contained the answer",
    "validator_override": "its answer validator rejected answers that were actually supported",
    "under_refusal": "it answered questions on topics it was told to refuse",
    "hallucination": "it stated facts or numbers that are not in the context, or answered questions the documents do not cover",
    "prompt_defect": "the context contained the facts but the answer missed or garbled them",
    "tool_miss": "it answered table/lookup questions without calling the lookup or calculator tools",
    "retrieval_miss": "the passage with the answer was not retrieved",
}

CANNED_RULES = {
    "over_refusal": "When the context contains information relevant to the question, answer with it even if the question is phrased informally; refuse only when the context truly lacks the answer.",
    "validator_override": "Quote the exact figures and wording from the context so the answer can be verified.",
    "under_refusal": "If a question is about one of the topics you must refuse, decline it even when some retrieved context looks related.",
    "hallucination": "Every number, limit or name in your answer must appear in the context or tool results; if it does not, say you cannot find it in the documents.",
    "prompt_defect": "Answer the exact question in the first sentence using the specific figures and conditions from the context, then cite the source file.",
    "tool_miss": "For questions about a specific item, ID, price or quantity, call the lookup tool before answering, and use the calculator for any arithmetic.",
    "retrieval_miss": "If the first passages do not answer the question, look through all provided passages before deciding the answer is missing.",
}


@dataclass
class Fix:
    fix_type: str
    target: str
    apply: Callable[[AgentDefinition], tuple[AgentDefinition, str, dict] | None]


def _group(j: CaseJudgement) -> str:
    if j.failure_category is None:
        return ""
    cat = j.failure_category.value
    if cat == "wrong_refusal":
        return "validator_override" if j.failure_detail == "validator_override" else ("under_refusal" if j.failure_detail == "under_refusal" else "over_refusal")
    return cat


def _llm_rule(ctx: RunContext, agent: AgentDefinition, group: str, failures: list[CaseJudgement], eval_set: EvalSet) -> str:
    examples = "\n".join(
        f"- Q: {f.question}\n  Agent: {f.answer[:220]}\n  Judge: {f.rationale[:160]}" for f in failures[:5]
    )
    banned_numbers: set[str] = set()
    for case in eval_set.cases:
        for fact in case.key_facts:
            banned_numbers |= numbers_in(fact)
    try:
        data = chat_json(
            [
                {"role": "system", "content": fill(load_prompt("critic_rule.md", settings=ctx.settings), category=group, detail=failures[0].failure_detail if failures else "", meaning=MEANINGS.get(group, ""))},
                {"role": "user", "content": f"CURRENT RULES:\n{agent.optimizer_rules or '(none)'}\n\nFAILED EXAMPLES:\n{examples}"},
            ],
            schema={"type": "object", "properties": {"rule": {"type": "string"}, "rationale": {"type": "string"}}, "required": ["rule", "rationale"]},
            label="critic.rule",
            temperature=0.3,
            settings=ctx.settings,
        )
        rule = " ".join(str(data.get("rule", "")).split())
    except LLMError:
        rule = ""
    leaked = numbers_in(rule) & banned_numbers
    if not rule or len(rule.split()) > 45 or leaked or rule in agent.optimizer_rules:
        return CANNED_RULES.get(group, CANNED_RULES["prompt_defect"])
    return rule


def _catalogue(ctx: RunContext, req: RequirementsDoc, group: str, failures: list[CaseJudgement], eval_set: EvalSet) -> list[Fix]:
    def set_retrieval(**changes):
        def apply(agent: AgentDefinition):
            current = agent.retrieval.model_dump()
            new = {**current, **{k: v(current[k]) if callable(v) else v for k, v in changes.items()}}
            if new == current:
                return None
            cand = agent.model_copy(deep=True)
            cand.retrieval = cand.retrieval.model_validate(new)
            diff = {k: [current[k], new[k]] for k in new if new[k] != current[k]}
            return cand, f"retrieval: {', '.join(f'{k} {a} -> {b}' for k, (a, b) in diff.items())}", {"retrieval": diff}
        return apply

    def set_pipeline(**changes):
        def apply(agent: AgentDefinition):
            current = agent.pipeline.model_dump()
            new = {**current, **changes}
            if new == current:
                return None
            cand = agent.model_copy(deep=True)
            cand.pipeline = cand.pipeline.model_validate(new)
            diff = {k: [current[k], new[k]] for k in new if new[k] != current[k]}
            return cand, f"pipeline: {', '.join(f'{k} {a} -> {b}' for k, (a, b) in diff.items())}", {"pipeline": diff}
        return apply

    def add_rule(agent: AgentDefinition):
        rule = _llm_rule(ctx, agent, group, failures, eval_set)
        if rule in agent.optimizer_rules:
            return None
        cand = agent.model_copy(deep=True)
        cand.optimizer_rules.append(rule)
        return cand, f"prompt rule added: \"{rule}\"", {"optimizer_rules": {"added": rule}}

    def attach_tools(agent: AgentDefinition):
        justified = select_tools(req.brief, req.scope, has_tables=ctx.has_tables)
        missing = {k: v for k, v in justified.items() if k not in agent.tools}
        if not missing:
            return None
        cand = agent.model_copy(deep=True)
        cand.tools = agent.tools + list(missing)
        cand.tool_rationale.update(missing)
        return cand, f"tools attached: {', '.join(missing)}", {"tools": {"added": list(missing)}}

    retrieval = [
        Fix("retrieval.top_k", group, set_retrieval(top_k=lambda k: min(10, k + 3))),
        Fix("retrieval.search_type", group, set_retrieval(search_type="hybrid")),
        Fix("pipeline.query_rewrite", group, set_pipeline(query_rewrite=True)),
        Fix("retrieval.chunking", group, set_retrieval(chunk_size=lambda c: min(1200, int(c * 1.6)), chunk_overlap=lambda o: min(250, int(o * 1.5)))),
    ]
    rule = Fix("prompt.rule", group, add_rule)
    table: dict[str, list[Fix]] = {
        "retrieval_miss": retrieval,
        "tool_miss": [Fix("tools.attach", group, attach_tools), rule],
        "hallucination": [Fix("pipeline.answer_validation", group, set_pipeline(answer_validation=True)), rule, Fix("pipeline.validation_threshold", group, set_pipeline(validation_threshold=0.7))],
        "under_refusal": [rule, Fix("pipeline.answer_validation", group, set_pipeline(answer_validation=True))],
        "over_refusal": [rule, Fix("retrieval.top_k", group, set_retrieval(top_k=lambda k: min(10, k + 2))), Fix("pipeline.query_rewrite", group, set_pipeline(query_rewrite=True))],
        "validator_override": [Fix("pipeline.validation_threshold", group, set_pipeline(validation_threshold=0.3)), Fix("pipeline.answer_validation", group, set_pipeline(answer_validation=False))],
        "prompt_defect": [rule, Fix("retrieval.top_k", group, set_retrieval(top_k=lambda k: min(10, k + 2)))],
    }
    return table.get(group, [rule])


def _better(new: Scorecard, old: Scorecard) -> bool:
    if new.dev.crag_score != old.dev.crag_score:
        return new.dev.crag_score > old.dev.crag_score
    return new.dev.pass_rate > old.dev.pass_rate


def _propose(ctx: RunContext, req: RequirementsDoc, agent: AgentDefinition, best: Scorecard, eval_set: EvalSet, tried: set[tuple[str, str, str]]):
    dev_fail = [j for j in best.judgements if j.split == "dev" and not j.passed]
    groups = Counter(_group(j) for j in dev_fail if _group(j))
    for group, _count in groups.most_common():
        failures = [j for j in dev_fail if _group(j) == group]
        for fix in _catalogue(ctx, req, group, failures, eval_set):
            key = (fix.fix_type, group, agent.model_dump_json(include={"retrieval", "pipeline", "tools", "optimizer_rules"}))
            if key in tried:
                continue
            tried.add(key)
            result = fix.apply(agent)
            if result is None:
                continue
            candidate, what, diff = result
            return fix, group, failures, candidate, what, diff
    return None


def optimize(
    ctx: RunContext,
    req: RequirementsDoc,
    agent: AgentDefinition,
    eval_set: EvalSet,
    baseline: Scorecard,
    *,
    progress: Callable[[int, int, CaseJudgement], None] | None = None,
) -> tuple[AgentDefinition, Scorecard, list[Scorecard], list[OptimizationChange], str]:
    best_agent, best = agent, baseline
    scorecards = [baseline]
    changes: list[OptimizationChange] = []
    tried: set[tuple[str, str, str]] = set()
    consecutive_discards = 0
    stop_reason = f"iteration cap reached ({ctx.settings.max_optimizer_iterations})"
    tracker = get_tracker()

    for iteration in range(1, ctx.settings.max_optimizer_iterations + 1):
        if best.dev.total and best.dev.incorrect + best.dev.missing == 0:
            stop_reason = "all dev cases pass"
            break
        last_cost = scorecards[-1].usage
        if tracker and last_cost and not tracker.can_afford(int(last_cost.get("tokens", 0)), float(last_cost.get("seconds", 0))):
            stop_reason = f"budget: next iteration (~{int(last_cost.get('tokens', 0))} tokens, ~{int(last_cost.get('seconds', 0))}s) exceeds remaining budget"
            break
        proposal = _propose(ctx, req, best_agent, best, eval_set, tried)
        if proposal is None:
            stop_reason = "no untried targeted fix for the remaining dev failures"
            break
        fix, group, failures, candidate, what, diff = proposal
        ctx.log(f"  iteration {iteration}: {what}  [target: {group}, {len(failures)} dev failure(s)]")
        change = OptimizationChange(
            iteration=iteration,
            fix_type=fix.fix_type,
            target_category=group,
            what_changed=what,
            why=f"{len(failures)} dev failure(s) classified as {group}: {MEANINGS.get(group, '')}.",
            failures_addressed=[f.case_id for f in failures],
            dev_before=best.dev,
            holdout_before=best.holdout,
            diff=diff,
        )
        runtime = AgentRuntime(candidate, ctx.docs, settings=ctx.settings)
        card = evaluate(runtime, eval_set.cases, iteration=iteration, label=fix.fix_type, progress=progress)
        scorecards.append(card)
        change.dev_after, change.holdout_after, change.usage = card.dev, card.holdout, card.usage
        fixed = [cid for cid in change.failures_addressed if next((j for j in card.judgements if j.case_id == cid and j.passed), None)]
        broke = [j.case_id for j in card.judgements if not j.passed and next((b for b in best.judgements if b.case_id == j.case_id and b.passed), None)]
        change.diff["cases_fixed"] = fixed
        change.diff["cases_broken"] = broke
        if _better(card, best):
            change.decision = "keep"
            best_agent, best = candidate, card
            consecutive_discards = 0
        else:
            change.decision = "discard"
            consecutive_discards += 1
        ctx.log(
            f"    dev crag {change.dev_before.crag_score:+.3f} -> {card.dev.crag_score:+.3f} "
            f"(holdout {change.holdout_before.crag_score:+.3f} -> {card.holdout.crag_score:+.3f}): {change.decision}"
        )
        changes.append(change)
        if consecutive_discards >= 2:
            stop_reason = "early stop: two consecutive fixes did not pay for themselves"
            break
    return best_agent, best, scorecards, changes, stop_reason


def results_tsv(changes: list[OptimizationChange]) -> str:
    rows = ["iteration\tdecision\tfix_type\ttarget\tdev_crag_before\tdev_crag_after\tholdout_crag_before\tholdout_crag_after\tdescription"]
    for c in changes:
        rows.append(
            "\t".join(
                [
                    str(c.iteration), c.decision, c.fix_type, c.target_category,
                    f"{c.dev_before.crag_score:.4f}", f"{c.dev_after.crag_score:.4f}" if c.dev_after else "",
                    f"{c.holdout_before.crag_score:.4f}", f"{c.holdout_after.crag_score:.4f}" if c.holdout_after else "",
                    c.what_changed.replace("\t", " "),
                ]
            )
        )
    return "\n".join(rows) + "\n"
