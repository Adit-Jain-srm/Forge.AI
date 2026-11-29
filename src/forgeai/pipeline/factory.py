"""End-to-end factory: brief + documents -> tested agent definition + honest report.

Each stage writes its artifact before the next starts, so `resume=True` continues an interrupted run.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from forgeai.budget import BudgetTracker, set_tracker
from forgeai.config import Settings, get_settings
from forgeai.ingest import load_folder
from forgeai.pipeline.context import AskFn, ReviewFn, RunContext
from forgeai.pipeline.evals import generate_eval_set
from forgeai.pipeline.generator import generate_agent
from forgeai.pipeline.intake import run_intake
from forgeai.pipeline.judge import evaluate, judge_self_test
from forgeai.pipeline.optimizer import optimize, results_tsv
from forgeai.pipeline.report import build_report, render_markdown
from forgeai.pipeline.tournament import run_tournament
from forgeai.runtime import AgentRuntime
from forgeai.schemas import AgentDefinition, CaseJudgement, EvalSet, FactoryReport, JudgeSelfTest, RequirementsDoc, Scorecard
from forgeai.utils import ensure_dir, read_json, write_json


@dataclass
class FactoryResult:
    requirements: RequirementsDoc
    agent: AgentDefinition
    eval_set: EvalSet
    report: FactoryReport
    out_dir: Path


def _progress(log: Callable[[str], None]) -> Callable[[int, int, CaseJudgement], None]:
    def show(i: int, n: int, j: CaseJudgement) -> None:
        mark = {"perfect": "+", "acceptable": "~", "missing": "?", "incorrect": "x"}[j.verdict]
        log(f"    [{i:>2}/{n}] {mark} {j.case_id} {j.case_type:<12} {j.failure_category.value if j.failure_category else ''}")
    return show


def run_factory(
    brief: str,
    docs_dir: Path,
    out_dir: Path,
    *,
    ask: AskFn | None = None,
    review: ReviewFn | None = None,
    resume: bool = False,
    settings: Settings | None = None,
    log: Callable[[str], None] = print,
) -> FactoryResult:
    s = settings or get_settings()
    docs_dir, out_dir = Path(docs_dir).resolve(), ensure_dir(Path(out_dir).resolve())
    tracker = BudgetTracker(limit_tokens=s.budget_tokens, limit_seconds=s.budget_seconds)
    set_tracker(tracker)
    started = time.time()
    try:
        docs = load_folder(docs_dir)
        ctx = RunContext(brief=brief.strip(), docs=docs, out_dir=out_dir, settings=s, log=log, ask=ask, review=review)
        progress = _progress(log)
        log(f"[1/7] Loaded {len(docs)} document(s): {', '.join(d.source for d in docs)}")

        req_path = out_dir / "requirements.json"
        if resume and req_path.exists():
            req = RequirementsDoc.model_validate(read_json(req_path))
            log("[2/7] Requirements: reused from previous run")
        else:
            log("[2/7] Intake interview + groundability guard")
            req = run_intake(ctx)
        for gap in req.groundability_gaps:
            log(f"  ! {gap.severity}: {gap.topic} - {gap.reason}")
        log(f"  tools: {req.recommended_tools or 'none'}")

        v0_path, cand_path = out_dir / "agent_definition.v0.json", out_dir / "prompt_candidates.json"
        if resume and v0_path.exists() and cand_path.exists():
            agent = AgentDefinition.model_validate(read_json(v0_path))
            candidates = [tuple(x) for x in read_json(cand_path)]
            log("[3/7] Agent definition: reused")
        else:
            log("[3/7] Compiling agent definition")
            agent, candidates = generate_agent(ctx, req)
            write_json(v0_path, agent)
            write_json(cand_path, [list(c) for c in candidates])
        log(f"  {agent.name}: archetype {agent.archetype}, tools {agent.tools or 'none'}, {agent.retrieval.search_type} retrieval")

        evals_path = out_dir / "eval_set.json"
        if resume and evals_path.exists():
            eval_set = EvalSet.model_validate(read_json(evals_path))
            log(f"[4/7] Eval set: reused ({len(eval_set.cases)} cases)")
        else:
            log("[4/7] Generating and validating the eval set")
            eval_set = generate_eval_set(ctx, req, name=f"{agent.name}_evals")
            write_json(evals_path, eval_set)
            write_json(out_dir / "eval_generation_log.json", eval_set.generation_stats)
        fin = eval_set.generation_stats.get("final", {})
        log(f"  {len(eval_set.cases)} cases: {fin.get('by_type', {})} ({fin.get('dev')} dev / {fin.get('holdout')} holdout)")
        if len(eval_set.cases) < s.min_eval_cases:
            raise RuntimeError(
                f"Eval set has only {len(eval_set.cases)} cases (need ≥{s.min_eval_cases}). "
                "Refusing to continue with a dishonest scorecard — check Ollama connectivity and eval_generation_log.json."
            )
        types = {c.case_type.value for c in eval_set.cases}
        if "answerable" not in types or "out_of_scope" not in types:
            raise RuntimeError(
                f"Eval set missing required case types (have {sorted(types)}). "
                "Need both answerable and out_of_scope cases before judging."
            )

        log("[5/7] Judge self-test")
        self_test: JudgeSelfTest = judge_self_test(eval_set, s)
        write_json(out_dir / "judge_self_test.json", self_test)
        log(f"  {self_test.correct}/{self_test.total} probes judged as expected")

        log("[6/7] Prompt tournament + critic-optimizer loop")
        agent, tournament = run_tournament(ctx, agent, list(candidates), eval_set, progress)
        write_json(out_dir / "tournament.json", [t.model_dump() for t in tournament])
        log("  baseline evaluation of the tournament winner")
        baseline: Scorecard = evaluate(AgentRuntime(agent, docs, settings=s), eval_set.cases, iteration=0, label="baseline", progress=progress)
        log(f"  baseline: dev {baseline.dev.pass_rate:.0%} (crag {baseline.dev.crag_score:+.2f}), holdout {baseline.holdout.pass_rate:.0%}")
        final_agent, final, scorecards, changes, stop_reason = optimize(ctx, req, agent, eval_set, baseline, progress=progress)
        final_agent.version = f"1.{sum(c.decision == 'keep' for c in changes)}.0"

        log("[7/7] Writing artifacts and report")
        write_json(out_dir / "agent_definition.json", final_agent)
        write_json(out_dir / "scorecards.json", [c.model_dump() for c in scorecards])
        write_json(out_dir / "iteration_logs.json", [c.model_dump() for c in changes])
        (out_dir / "results.tsv").write_text(results_tsv(changes), encoding="utf-8")
        report = build_report(req, final_agent, eval_set, baseline, final, scorecards, changes, tournament, self_test, stop_reason, tracker.summary())
        write_json(out_dir / "report.json", report)
        (out_dir / "report.md").write_text(render_markdown(report, req, final_agent, eval_set), encoding="utf-8")
        write_json(
            out_dir / "run_manifest.json",
            {
                "brief": brief.strip(),
                "docs_dir": str(docs_dir),
                "docs_dir_relative": os.path.relpath(docs_dir, out_dir).replace("\\", "/"),
                "documents": [{"source": d.source, "kind": d.kind, "fingerprint": d.fingerprint} for d in docs],
                "llm_model": s.llm_model,
                "judge_model": s.effective_judge_model(),
                "embed_model": s.embed_model,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
                "duration_seconds": round(time.time() - started, 1),
                "budget": tracker.summary(),
                "resumed": resume,
            },
        )
        log(f"Done in {time.time() - started:.0f}s. Holdout {final.holdout.pass_rate:.0%} (crag {final.holdout.crag_score:+.2f}), dev {final.dev.pass_rate:.0%}. Report: {out_dir / 'report.md'}")
        return FactoryResult(requirements=req, agent=final_agent, eval_set=eval_set, report=report, out_dir=out_dir)
    finally:
        set_tracker(None)


def load_run(run_dir: Path) -> tuple[AgentDefinition, Path]:
    """Load a run's final agent and locate its documents (relative path first, so committed runs are portable)."""
    run_dir = Path(run_dir).resolve()
    agent = AgentDefinition.model_validate(read_json(run_dir / "agent_definition.json"))
    candidates: list[Path] = []
    manifest = run_dir / "run_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("docs_dir_relative"):
            candidates.append((run_dir / data["docs_dir_relative"]).resolve())
        if data.get("docs_dir"):
            candidates.append(Path(data["docs_dir"]))
    candidates.append(run_dir.parent / "documents")
    for path in candidates:
        if path.is_dir():
            return agent, path
    raise FileNotFoundError(f"Could not locate the documents for run {run_dir}; pass --docs explicitly.")
