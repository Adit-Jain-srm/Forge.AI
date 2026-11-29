"""Prompt tournament: candidate system prompts compete on a stratified slice of the dev split."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

from forgeai.pipeline.context import RunContext
from forgeai.pipeline.judge import evaluate
from forgeai.runtime import AgentRuntime
from forgeai.schemas import AgentDefinition, CaseJudgement, EvalCase, EvalSet, TournamentEntry


def tournament_slice(eval_set: EvalSet, n: int) -> list[EvalCase]:
    groups: dict[str, list[EvalCase]] = defaultdict(list)
    for case in eval_set.split("dev"):
        groups[f"{case.case_type.value}:{case.subtype}"].append(case)
    picked: list[EvalCase] = []
    while len(picked) < n and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(picked) < n:
                picked.append(groups[key].pop(0))
    return picked


def run_tournament(
    ctx: RunContext,
    agent: AgentDefinition,
    candidates: list[tuple[str, str]],
    eval_set: EvalSet,
    progress: Callable[[int, int, CaseJudgement], None] | None = None,
) -> tuple[AgentDefinition, list[TournamentEntry]]:
    if len(candidates) < 2:
        return agent, []
    cases = tournament_slice(eval_set, ctx.settings.tournament_cases)
    entries: list[TournamentEntry] = []
    for style, prompt in candidates:
        cand = agent.model_copy(deep=True, update={"system_prompt": prompt})
        card = evaluate(AgentRuntime(cand, ctx.docs, settings=ctx.settings), cases, iteration=-1, label=f"tournament:{style}", progress=progress)
        entries.append(TournamentEntry(style=style, system_prompt=prompt, metrics=card.dev))
        ctx.log(f"  {style:<8} dev-slice crag {card.dev.crag_score:+.3f}  pass {card.dev.pass_rate:.0%}")
    best = max(range(len(entries)), key=lambda i: (entries[i].metrics.crag_score, entries[i].metrics.pass_rate, -len(entries[i].system_prompt)))
    entries[best].winner = True
    winner = agent.model_copy(deep=True, update={"system_prompt": entries[best].system_prompt})
    winner.provenance = {**winner.provenance, "style": entries[best].style, "tournament_cases": [c.id for c in cases]}
    return winner, entries
