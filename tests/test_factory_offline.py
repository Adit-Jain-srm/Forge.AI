"""End-to-end factory run against the scripted fake backend (no Ollama needed)."""

import json

from forgeai.pipeline.evals import _copies_excerpt
from forgeai.pipeline.factory import load_run, run_factory
from forgeai.pipeline.optimizer import results_tsv
from forgeai.pipeline.regress import run_regression
from forgeai.runtime import AgentRuntime
from forgeai.ingest import load_folder
from forgeai.schemas import EvalSet

# References point into canonical Document.text (CSV rows are rendered), not raw file bytes.

BRIEF = "I need an assistant that answers leave and expense policy questions for office staff. It must refuse legal advice and salary negotiation."


def test_full_factory_run(corpus, tmp_path):
    out = tmp_path / "run"
    logs: list[str] = []
    result = run_factory(BRIEF, corpus, out, log=logs.append)

    for name in (
        "requirements.json", "agent_definition.v0.json", "agent_definition.json", "eval_set.json", "eval_generation_log.json",
        "judge_self_test.json", "tournament.json", "scorecards.json", "iteration_logs.json", "results.tsv", "report.json", "report.md", "run_manifest.json",
    ):
        assert (out / name).exists(), name

    req = json.loads((out / "requirements.json").read_text(encoding="utf-8"))
    assert req["recommended_tools"] == []  # HR-style brief: no tools
    statuses = {g["topic"]: g["status"] for g in req["groundability"]}
    assert statuses.get("live stock price") == "needs_live_data"
    assert "live stock price" in req["must_refuse_topics"]

    evals = EvalSet.model_validate_json((out / "eval_set.json").read_text(encoding="utf-8"))
    assert len(evals.cases) >= 20
    types = {c.case_type.value for c in evals.cases}
    assert types == {"answerable", "out_of_scope", "edge"}
    assert {c.split for c in evals.cases} == {"dev", "holdout"}
    docs_by_source = {d.source: d.text for d in load_folder(corpus)}
    for c in evals.cases:
        for ref in c.references:
            assert ref.text.strip() in docs_by_source[ref.source]

    report = (out / "report.md").read_text(encoding="utf-8")
    for section in ("## Result", "## Honesty note", "## What still fails", "## Per-iteration scorecard", "## Trust checks"):
        assert section in report
    assert result.report.final_overall.total == len(evals.cases)
    assert result.report.judge_self_test.correct == result.report.judge_self_test.total
    assert len(result.report.tournament) == 3 and sum(t.winner for t in result.report.tournament) == 1

    agent, docs_dir = load_run(out)
    trace = AgentRuntime(agent, load_folder(docs_dir)).answer("How many paid sick days do staff receive?")
    assert not trace.refused and "10" in trace.answer and trace.citations == ["leave_policy.md"]


def test_resume_reuses_artifacts(corpus, tmp_path, fake_backend):
    out = tmp_path / "run"
    run_factory(BRIEF, corpus, out, log=lambda m: None)
    fake_backend.calls.clear()
    run_factory(BRIEF, corpus, out, resume=True, log=lambda m: None)
    assert not any(c.startswith(("intake.", "eval.", "gen.")) for c in fake_backend.calls)


def test_regression_mode_flags_changed_documents(corpus, tmp_path):
    out = tmp_path / "run"
    run_factory(BRIEF, corpus, out, log=lambda m: None)
    changed = tmp_path / "docs_v2"
    changed.mkdir()
    for f in corpus.iterdir():
        text = f.read_text(encoding="utf-8")
        if f.name == "leave_policy.md":
            text = text.replace("Staff receive 10 paid sick days per year.", "Staff receive 8 paid sick days per year.")
        (changed / f.name).write_text(text, encoding="utf-8")
    result = run_regression(out, changed, tmp_path / "regress", log=lambda m: None)
    assert (tmp_path / "regress" / "regression.md").exists()
    evals = EvalSet.model_validate_json((out / "eval_set.json").read_text(encoding="utf-8"))
    sick_cases = {c.id for c in evals.cases if any("10 paid sick days" in r.text for r in c.references)}
    flagged = {r["case_id"] for r in result["invalidated_cases"]}
    assert sick_cases <= flagged


def test_question_copy_guard():
    assert _copies_excerpt("Is it true that staff receive 10 paid sick days per year?", "staff receive 10 paid sick days per year")
    assert not _copies_excerpt("How many sick days do I get?", "Staff receive 10 paid sick days per year.")


def test_results_tsv_header_only_when_no_changes():
    assert results_tsv([]).startswith("iteration\tdecision")
