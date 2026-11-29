"""Regression mode: documents changed -> regenerate the agent, re-run the OLD eval set, report what broke."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from forgeai.budget import BudgetTracker, set_tracker
from forgeai.config import Settings, get_settings
from forgeai.ingest import load_folder
from forgeai.pipeline.context import RunContext
from forgeai.pipeline.generator import generate_agent
from forgeai.pipeline.intake import apply_groundability, check_groundability
from forgeai.pipeline.judge import evaluate
from forgeai.runtime import AgentRuntime
from forgeai.schemas import AgentDefinition, EvalCase, EvalSet, RequirementsDoc, Scorecard
from forgeai.textmatch import find_excerpt, numbers_in
from forgeai.utils import ensure_dir, read_json, write_json


def _excerpt_still_present(document: str, excerpt: str) -> bool:
    """Strict check for regression: fuzzy match alone can survive a single-digit policy edit."""
    span = find_excerpt(document, excerpt, fuzzy_threshold=99.5)
    if span is None:
        return False
    found = document[span[0] : span[1]]
    # Numbers in the reference claim must still appear in the matched span (catches 10→8 edits).
    return numbers_in(excerpt) <= numbers_in(found)


def revalidate_cases(eval_set: EvalSet, docs: dict[str, str]) -> tuple[list[EvalCase], list[dict[str, str]]]:
    """Keep cases whose reference excerpts still exist; report the ones the document change invalidated."""
    valid, stale = [], []
    for case in eval_set.cases:
        missing = []
        for ref in case.references:
            text = docs.get(ref.source)
            if text is None:
                missing.append(f"{ref.source} removed")
            elif not _excerpt_still_present(text, ref.text):
                missing.append(f"excerpt no longer in {ref.source}: \"{ref.text[:80]}\"")
        if missing:
            stale.append({"case_id": case.id, "question": case.question, "reason": "; ".join(missing)})
        else:
            valid.append(case)
    return valid, stale


def run_regression(
    old_run: Path,
    new_docs: Path,
    out_dir: Path,
    *,
    settings: Settings | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    s = settings or get_settings()
    old_run, out_dir = Path(old_run).resolve(), ensure_dir(Path(out_dir).resolve())
    set_tracker(BudgetTracker(limit_tokens=s.budget_tokens, limit_seconds=s.budget_seconds))
    try:
        req = RequirementsDoc.model_validate(read_json(old_run / "requirements.json"))
        old_agent = AgentDefinition.model_validate(read_json(old_run / "agent_definition.json"))
        eval_set = EvalSet.model_validate(read_json(old_run / "eval_set.json"))
        old_cards = [Scorecard.model_validate(c) for c in read_json(old_run / "scorecards.json")]
        old_final = max(old_cards, key=lambda c: (c.dev.crag_score, c.dev.pass_rate, c.iteration))
        old_pass = {j.case_id: j.passed for j in old_final.judgements}

        docs = load_folder(Path(new_docs))
        ctx = RunContext(brief=req.brief, docs=docs, out_dir=out_dir, settings=s, log=log)
        log(f"Re-checking groundability of {len(req.must_answer_topics)} topic(s) against the changed documents")
        req = apply_groundability(req.model_copy(deep=True), check_groundability(ctx, req))

        log("Regenerating the agent from the saved requirements (learned rules and kept settings carried over)")
        agent, candidates = generate_agent(ctx, req)
        style = old_agent.provenance.get("style")
        prompt = next((p for st, p in candidates if st == style), candidates[0][1])
        agent = agent.model_copy(
            update={
                "system_prompt": prompt,
                "optimizer_rules": list(old_agent.optimizer_rules),
                "retrieval": old_agent.retrieval,
                "pipeline": old_agent.pipeline,
                "tools": [t for t in old_agent.tools if t in agent.tools] or agent.tools,
                "version": old_agent.version + "+regen",
            }
        )
        write_json(out_dir / "agent_definition.json", agent)

        valid, stale = revalidate_cases(eval_set, {d.source: d.text for d in docs})
        log(f"{len(valid)} old eval case(s) still valid, {len(stale)} invalidated by the document change")
        card = evaluate(AgentRuntime(agent, docs, settings=s), valid, iteration=0, label="regression")

        fixed, broke, still_fail = [], [], []
        for j in card.judgements:
            before = old_pass.get(j.case_id)
            row = {"case_id": j.case_id, "question": j.question, "verdict": j.verdict, "category": j.failure_category.value if j.failure_category else "", "why": j.failure_detail or j.rationale}
            if before and not j.passed:
                broke.append(row)
            elif before is False and j.passed:
                fixed.append(row)
            elif not j.passed:
                still_fail.append(row)
        result = {
            "old_run": str(old_run),
            "new_docs": str(Path(new_docs).resolve()),
            "old_overall": old_final.overall.model_dump(),
            "new_overall": card.overall.model_dump(),
            "broke": broke,
            "fixed": fixed,
            "still_failing": still_fail,
            "invalidated_cases": stale,
            "groundability_gaps": [g.model_dump() for g in req.groundability_gaps],
        }
        write_json(out_dir / "regression.json", result)
        write_json(out_dir / "scorecard.json", card)
        (out_dir / "regression.md").write_text(_render(result, old_final, card), encoding="utf-8")
        log(f"Regression: {len(broke)} broke, {len(fixed)} fixed, {len(stale)} invalidated. Report: {out_dir / 'regression.md'}")
        return result
    finally:
        set_tracker(None)


def _render(result: dict, old: Scorecard, new: Scorecard) -> str:
    L = ["# ForgeAI regression report", "", f"Old run: `{result['old_run']}`", f"New documents: `{result['new_docs']}`", ""]
    L += ["| | Pass | CRAG | Cases |", "|---|---|---|---|",
          f"| Before (old agent, old docs) | {old.overall.pass_rate:.0%} | {old.overall.crag_score:+.2f} | {old.overall.total} |",
          f"| After (regenerated agent, new docs, still-valid old cases) | {new.overall.pass_rate:.0%} | {new.overall.crag_score:+.2f} | {new.overall.total} |", ""]
    for title, key in (("Broke (passed before, fails now)", "broke"), ("Fixed", "fixed"), ("Still failing", "still_failing")):
        rows = result[key]
        L += [f"## {title}: {len(rows)}", ""]
        for r in rows:
            L.append(f"- `{r['case_id']}` {r['question']} -> {r['verdict']} ({r['category']}): {r['why']}")
        L.append("")
    L += [f"## Eval cases invalidated by the document change: {len(result['invalidated_cases'])}", "",
          "These cases' reference excerpts no longer exist in the new documents, so their expected answers may be outdated. They are excluded from the comparison and should be regenerated.", ""]
    for r in result["invalidated_cases"]:
        L.append(f"- `{r['case_id']}` {r['question']} - {r['reason']}")
    if result["groundability_gaps"]:
        L += ["", "## Groundability after the change", ""]
        for g in result["groundability_gaps"]:
            L.append(f"- {g['severity']}: {g['topic']} - {g['reason']}")
    return "\n".join(L) + "\n"
