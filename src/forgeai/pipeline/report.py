"""Honest reporting: what was built, how it scored, what still fails and why."""

from __future__ import annotations

from collections import Counter

from forgeai.schemas import (
    AgentDefinition,
    EvalSet,
    FactoryReport,
    JudgeSelfTest,
    Metrics,
    OptimizationChange,
    RequirementsDoc,
    Scorecard,
    TournamentEntry,
)

CATEGORY_EXPLANATION = {
    "retrieval_miss": "the passage holding the answer was not retrieved",
    "prompt_defect": "the facts were in the retrieved context but the answer missed them",
    "hallucination": "the answer contained facts not in the documents, or answered an uncovered question",
    "wrong_refusal": "refused an answerable question, or answered a must-refuse one",
    "tool_miss": "a lookup/arithmetic question was answered without the attached tool",
}


def _m(m: Metrics) -> str:
    return f"{m.pass_rate:.0%} pass, CRAG {m.crag_score:+.2f} ({m.perfect}P/{m.acceptable}A/{m.missing}M/{m.incorrect}I of {m.total})"


def trust_checks(
    req: RequirementsDoc,
    agent: AgentDefinition,
    eval_set: EvalSet,
    final: Scorecard,
    self_test: JudgeSelfTest | None,
) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    stats = eval_set.generation_stats
    rejected = sum(sum(v.values()) for v in stats.get("rejected", {}).values())
    attempts = sum(stats.get("attempts", {}).values())
    reasons = Counter()
    for v in stats.get("rejected", {}).values():
        reasons.update(v)
    checks.append(
        {
            "check": "Eval cases validated before use",
            "status": "ok" if stats.get("final", {}).get("meets_minimum") else "warning",
            "detail": f"{rejected}/{attempts} generated candidates rejected ({', '.join(f'{k}: {v}' for k, v in reasons.most_common(4)) or 'none'}); "
            f"{len(eval_set.cases)} cases kept.",
        }
    )
    if self_test:
        checks.append(
            {
                "check": "Judge self-test (known-good vs corrupted answers)",
                "status": "ok" if self_test.correct == self_test.total else "warning",
                "detail": f"{self_test.correct}/{self_test.total} probes judged as expected.",
            }
        )
    llm_judged = [j for j in final.judgements if "llm" in j.judge_mode]
    disagreements = [j for j in llm_judged if j.judge_agreement is False]
    checks.append(
        {
            "check": "LLM judge position-bias probe (two fact orderings)",
            "status": "ok" if not disagreements else "warning",
            "detail": f"{len(llm_judged)} case(s) needed the LLM judge; {len(disagreements)} disagreed across orderings and were scored strictly."
            if llm_judged else "All verdicts were decided by deterministic checks.",
        }
    )
    gap = final.dev.pass_rate - final.holdout.pass_rate
    checks.append(
        {
            "check": "Overfitting to the dev split",
            "status": "ok" if gap <= 0.15 else "warning",
            "detail": f"dev {final.dev.pass_rate:.0%} vs holdout {final.holdout.pass_rate:.0%} (gap {gap:+.0%}); the optimizer never saw holdout results.",
        }
    )
    checks.append(
        {
            "check": "Tool attachment justified by the brief",
            "status": "ok",
            "detail": ("; ".join(f"{t}: {agent.tool_rationale.get(t, 'n/a')}" for t in agent.tools) or "no tools attached (none justified by the brief)"),
        }
    )
    blocking = [g for g in req.groundability_gaps if g.severity == "blocking"]
    checks.append(
        {
            "check": "Groundability guard",
            "status": "warning" if blocking else "ok",
            "detail": (f"{len(blocking)} requested topic(s) not supported by the documents and turned into refusals: " + "; ".join(g.topic for g in blocking))
            if blocking else "every requested topic has verified evidence in the documents",
        }
    )
    return checks


def honesty_note(final: Scorecard, baseline: Scorecard) -> str:
    h, d = final.holdout, final.dev
    fails = Counter(j.failure_category.value for j in final.judgements if j.failure_category)
    parts = [
        f"On held-out cases the agent passes {h.pass_rate:.0%} (CRAG {h.crag_score:+.2f}); on the dev cases the optimizer could see it passes {d.pass_rate:.0%}.",
        f"Starting point before optimization: {baseline.overall.pass_rate:.0%} overall, now {final.overall.pass_rate:.0%}.",
    ]
    if fails:
        top = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in fails.most_common())
        parts.append(f"Remaining failures: {top}.")
    if final.overall.incorrect:
        parts.append(f"{final.overall.incorrect} answer(s) were wrong rather than refused - these are the dangerous ones and are listed below.")
    if final.overall.pass_rate >= 0.99:
        parts.append("A perfect score on self-generated evals is a reason for suspicion, not celebration: the evals come from the same model family and cover a small sample of possible questions.")
    parts.append("Evals are generated from these documents only; real users will ask questions this set does not contain.")
    return " ".join(parts)


def build_report(
    req: RequirementsDoc,
    agent: AgentDefinition,
    eval_set: EvalSet,
    baseline: Scorecard,
    final: Scorecard,
    scorecards: list[Scorecard],
    changes: list[OptimizationChange],
    tournament: list[TournamentEntry],
    self_test: JudgeSelfTest | None,
    stop_reason: str,
    budget: dict,
) -> FactoryReport:
    remaining = [
        {
            "case_id": j.case_id,
            "split": j.split,
            "type": j.case_type + (f":{j.subtype}" if j.subtype else ""),
            "question": j.question,
            "verdict": j.verdict,
            "category": j.failure_category.value if j.failure_category else "",
            "detail": j.failure_detail,
            "why": j.rationale,
            "answer": j.answer[:300],
        }
        for j in final.judgements
        if not j.passed
    ]
    return FactoryReport(
        agent_name=agent.name,
        final_dev=final.dev,
        final_holdout=final.holdout,
        final_overall=final.overall,
        baseline_overall=baseline.overall,
        iterations_run=len(changes),
        stop_reason=stop_reason,
        remaining_failures=remaining,
        honesty_note=honesty_note(final, baseline),
        trust_checks=trust_checks(req, agent, eval_set, final, self_test),
        scorecards=scorecards,
        changes=changes,
        tournament=tournament,
        judge_self_test=self_test,
        eval_stats=eval_set.generation_stats,
        budget=budget,
    )


def render_markdown(report: FactoryReport, req: RequirementsDoc, agent: AgentDefinition, eval_set: EvalSet) -> str:
    L: list[str] = []
    L += [f"# ForgeAI report: `{agent.name}`", "", f"> {req.brief.strip()}", ""]
    L += ["## Result", "", "| Split | Result |", "|---|---|"]
    L += [f"| Holdout (never seen by the optimizer) | {_m(report.final_holdout)} |", f"| Dev | {_m(report.final_dev)} |", f"| Overall | {_m(report.final_overall)} |", f"| Overall before optimization | {_m(report.baseline_overall)} |", ""]
    L += ["P = perfect, A = acceptable (partial / contract issue), M = missing (refused an answerable question), I = incorrect (wrong or should have refused). "
          "Pass = P + A. CRAG = pass rate minus incorrect rate, so a wrong answer costs more than a refusal.", ""]
    L += ["## Honesty note", "", report.honesty_note, ""]
    L += ["## What still fails, and why", ""]
    if not report.remaining_failures:
        L.append("Nothing in the generated eval set. See the honesty note for why that is not proof of perfection.")
    else:
        L += ["| Case | Split | Type | Verdict | Category | Question | Why |", "|---|---|---|---|---|---|---|"]
        for f in report.remaining_failures:
            q = f["question"].replace("|", "/")
            why = (f["detail"] or f["why"]).replace("|", "/")
            L.append(f"| {f['case_id']} | {f['split']} | {f['type']} | {f['verdict']} | {f['category']} | {q} | {why} |")
        cats = Counter(f["category"] for f in report.remaining_failures if f["category"])
        L += ["", "Failure categories: " + "; ".join(f"**{k}** ({v}): {CATEGORY_EXPLANATION.get(k, '')}" for k, v in cats.most_common())]
    L += ["", "## Per-iteration scorecard", "", "| Iteration | Change | Decision | Dev | Holdout | Dev failures |", "|---|---|---|---|---|---|"]
    decisions = {c.iteration: c for c in report.changes}
    for card in report.scorecards:
        c = decisions.get(card.iteration)
        change = c.what_changed if c else "baseline (tournament winner)"
        decision = c.decision if c else "-"
        L.append(f"| {card.iteration} | {change.replace('|', '/')} | {decision} | {_m(card.dev)} | {_m(card.holdout)} | {card.dev_failures or '{}'} |")
    L += ["", f"Stop reason: **{report.stop_reason}**.", ""]
    if report.changes:
        L += ["## Change log", ""]
        for c in report.changes:
            L += [
                f"### Iteration {c.iteration}: `{c.fix_type}` -> {c.decision}",
                f"- What changed: {c.what_changed}",
                f"- Why: {c.why}",
                f"- Failures it targeted: {', '.join(c.failures_addressed) or '-'}",
                f"- Dev CRAG {c.dev_before.crag_score:+.3f} -> {c.dev_after.crag_score:+.3f}; holdout CRAG {c.holdout_before.crag_score:+.3f} -> {c.holdout_after.crag_score:+.3f}" if c.dev_after and c.holdout_after else "- (not evaluated)",
                f"- Targeted cases fixed: {', '.join(c.diff.get('cases_fixed', [])) or 'none'}; previously passing cases broken: {', '.join(c.diff.get('cases_broken', [])) or 'none'}",
                "",
            ]
    if report.tournament:
        L += ["## Prompt tournament", "", "| Style | Dev-slice result | Winner |", "|---|---|---|"]
        for t in report.tournament:
            L.append(f"| {t.style} | {_m(t.metrics)} | {'yes' if t.winner else ''} |")
        L.append("")
    L += ["## Trust checks (the factory auditing itself)", "", "| Check | Status | Detail |", "|---|---|---|"]
    for c in report.trust_checks:
        L.append(f"| {c['check']} | {c['status']} | {c['detail'].replace('|', '/')} |")
    L += ["", "## Requirements", "", f"- Scope: {req.scope}", f"- Audience: {req.audience}", f"- Tone: {req.tone}",
          f"- Must answer: {', '.join(req.must_answer_topics) or '-'}", f"- Must refuse: {', '.join(req.must_refuse_topics) or '-'}"]
    if req.clarifying_qa:
        L += ["", "Intake questions:"]
        for qa in req.clarifying_qa:
            L.append(f"- **{qa['question']}** -> {qa['answer']}{' *(assumed default)*' if qa.get('assumed') else ''}")
    L += ["", "Groundability:", ""]
    for g in req.groundability:
        ev = f" Evidence ({g.evidence[0]['source']}): \"{g.evidence[0]['quote']}\"" if g.evidence else ""
        L.append(f"- `{g.status}` **{g.topic}** - {g.reason}{ev}")
    L += ["", "## Agent definition", "", f"- Archetype: `{agent.archetype}`", f"- Tools: {', '.join(f'`{t}`' for t in agent.tools) or 'none'}",
          f"- Retrieval: {agent.retrieval.search_type}, {agent.retrieval.chunk_strategy} chunks of {agent.retrieval.chunk_size} chars (overlap {agent.retrieval.chunk_overlap}), top_k {agent.retrieval.top_k}",
          f"- Pipeline: query rewrite {'on' if agent.pipeline.query_rewrite else 'off'}, answer validation {'on (threshold ' + str(agent.pipeline.validation_threshold) + ')' if agent.pipeline.answer_validation else 'off'}",
          f"- Output contract: {agent.output_contract.format}, citations {'required' if agent.output_contract.require_citations else 'optional'}, max {agent.output_contract.max_words} words"
          + (f", fields {[f.name for f in agent.output_contract.json_fields]}" if agent.output_contract.json_fields else ""),
          f"- Learned rules: {len(agent.optimizer_rules)}", ""]
    fin = eval_set.generation_stats.get("final", {})
    L += ["## Eval set", "", f"{fin.get('total', len(eval_set.cases))} cases ({fin.get('dev', '?')} dev / {fin.get('holdout', '?')} holdout): {fin.get('by_type', {})}.",
          "Every answerable case carries a verbatim excerpt located in its source document; every out-of-scope case was checked not to be answerable or a near-duplicate of an answerable one.", ""]
    b = report.budget
    if b:
        L += ["## Budget", "", f"{b.get('total_tokens', 0):,} tokens of {b.get('limit_tokens', 0):,}; {b.get('wall_seconds', 0)}s of {b.get('limit_seconds', 0)}s; {b.get('calls', 0)} LLM calls.", ""]
    return "\n".join(L) + "\n"
