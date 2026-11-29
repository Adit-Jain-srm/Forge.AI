"""ForgeAI command line: forge, chat, ask, evaluate, regress, ui."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from forgeai.config import get_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help="ForgeAI - the agent that builds agents.")
console = Console()


def _apply_overrides(model: str | None, judge_model: str | None, budget_tokens: int | None, budget_seconds: float | None) -> None:
    if model:
        os.environ["FORGEAI_LLM_MODEL"] = model
    if judge_model:
        os.environ["FORGEAI_JUDGE_MODEL"] = judge_model
    if budget_tokens:
        os.environ["FORGEAI_BUDGET_TOKENS"] = str(budget_tokens)
    if budget_seconds:
        os.environ["FORGEAI_BUDGET_SECONDS"] = str(budget_seconds)
    get_settings.cache_clear()


def _read_brief(brief: str | None, brief_file: Path | None) -> str:
    if brief_file:
        if not brief_file.exists():
            raise typer.BadParameter(f"Brief file not found: {brief_file}")
        return brief_file.read_text(encoding="utf-8").strip()
    if brief:
        return brief.strip()
    raise typer.BadParameter("Provide --brief or --brief-file.")


def _ask(question: str, default: str) -> str:
    console.print(f"[bold cyan]{question}[/bold cyan]")
    return Prompt.ask("  answer", default=default)


def _review(path: Path) -> bool:
    data = json.loads(path.read_text(encoding="utf-8"))
    table = Table(title="Requirements (human checkpoint)", show_lines=True)
    table.add_column("Field")
    table.add_column("Value")
    for key in ("scope", "audience", "tone", "must_answer_topics", "must_refuse_topics", "recommended_tools"):
        value = data.get(key)
        table.add_row(key, ", ".join(value) if isinstance(value, list) else str(value))
    gaps = data.get("groundability_gaps") or []
    table.add_row("groundability_gaps", "\n".join(f"{g['severity']}: {g['topic']}" for g in gaps) or "none")
    console.print(table)
    while True:
        choice = Prompt.ask("Approve, edit the file, or abort?", choices=["approve", "edit", "abort"], default="approve")
        if choice == "approve":
            return True
        if choice == "abort":
            raise typer.Exit(code=1)
        console.print(f"Edit [bold]{path}[/bold] in your editor, save, then press Enter.")
        input()
        try:
            from forgeai.schemas import RequirementsDoc

            RequirementsDoc.model_validate_json(path.read_text(encoding="utf-8"))
            console.print("[green]Edited requirements are valid.[/green]")
            return True
        except Exception as exc:  # noqa: BLE001 - show validation errors and loop
            console.print(f"[red]Invalid requirements file: {exc}[/red]")


@app.command()
def forge(
    docs: Path = typer.Option(..., "--docs", "-d", help="Folder of knowledge documents (pdf, docx, md, txt, csv, html)."),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder for all artifacts."),
    brief: Optional[str] = typer.Option(None, "--brief", "-b", help="One-paragraph brief."),
    brief_file: Optional[Path] = typer.Option(None, "--brief-file", help="Text file containing the brief."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Unattended: accept the interviewer's default answers."),
    review: bool = typer.Option(False, "--review", help="Human checkpoint: approve/edit requirements before generation."),
    resume: bool = typer.Option(False, "--resume", help="Reuse artifacts already in --out (requirements, agent v0, eval set)."),
    model: Optional[str] = typer.Option(None, "--model", help="Ollama model for all stages."),
    judge_model: Optional[str] = typer.Option(None, "--judge-model", help="Separate Ollama model for the LLM judge."),
    budget_tokens: Optional[int] = typer.Option(None, "--budget-tokens"),
    budget_seconds: Optional[float] = typer.Option(None, "--budget-seconds"),
) -> None:
    """Run the factory: intake -> groundability -> agent -> evals -> tournament -> optimize -> report."""
    _apply_overrides(model, judge_model, budget_tokens, budget_seconds)
    from forgeai.pipeline.factory import run_factory

    text = _read_brief(brief, brief_file)
    console.print(Panel.fit(f"[bold]ForgeAI[/bold]\n{text}", border_style="cyan"))
    result = run_factory(
        text,
        docs,
        out,
        ask=None if yes else _ask,
        review=_review if review else None,
        resume=resume,
        log=lambda m: console.print(m, highlight=False),
    )
    r = result.report
    console.print(
        Panel.fit(
            f"Agent: [bold]{result.agent.name}[/bold]  tools: {', '.join(result.agent.tools) or 'none'}\n"
            f"Holdout: {r.final_holdout.pass_rate:.0%} pass, CRAG {r.final_holdout.crag_score:+.2f}   "
            f"Dev: {r.final_dev.pass_rate:.0%}   Before optimization: {r.baseline_overall.pass_rate:.0%}\n"
            f"{len(r.remaining_failures)} failing case(s) explained in {result.out_dir / 'report.md'}",
            border_style="green",
        )
    )


def _runtime(run: Path | None, agent: Path | None, docs: Path | None):
    from forgeai.pipeline.factory import load_run
    from forgeai.runtime import AgentRuntime

    if run:
        definition, docs_dir = load_run(run)
        from forgeai.ingest import load_folder

        return AgentRuntime(definition, load_folder(docs or docs_dir))
    if agent and docs:
        return AgentRuntime.from_paths(agent, docs)
    raise typer.BadParameter("Use --run RUN_DIR, or --agent agent_definition.json --docs DOCS_DIR.")


@app.command()
def chat(
    run: Optional[Path] = typer.Option(None, "--run", help="Factory output folder."),
    agent: Optional[Path] = typer.Option(None, "--agent", help="agent_definition.json"),
    docs: Optional[Path] = typer.Option(None, "--docs", "-d"),
    show_trace: bool = typer.Option(False, "--trace", help="Show retrieved passages and tool calls."),
) -> None:
    """Chat with any generated agent definition."""
    runtime = _runtime(run, agent, docs)
    console.print(Panel.fit(f"[bold]{runtime.agent.name}[/bold] - {runtime.agent.description}\nEmpty line or Ctrl+C to exit.", border_style="cyan"))
    history: list[dict[str, str]] = []
    while True:
        try:
            question = console.input("[bold cyan]you> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        trace = runtime.answer(question, history)
        console.print(Markdown(trace.answer))
        if trace.data:
            console.print_json(json.dumps(trace.data))
        meta = []
        if trace.citations:
            meta.append("sources: " + ", ".join(trace.citations))
        if trace.tool_calls:
            meta.append("tools: " + ", ".join(f"{t['name']}({json.dumps(t['arguments'])})" for t in trace.tool_calls))
        if trace.refused:
            meta.append("refused")
        console.print(f"[dim]{' | '.join(meta)}  ({trace.seconds}s)[/dim]")
        if show_trace:
            for r in trace.retrieved:
                console.print(f"[dim]  [{r['source']} {r['score']}] {r['text'][:140]!r}[/dim]")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": trace.answer}]


@app.command()
def ask(
    question: str = typer.Argument(...),
    run: Optional[Path] = typer.Option(None, "--run"),
    agent: Optional[Path] = typer.Option(None, "--agent"),
    docs: Optional[Path] = typer.Option(None, "--docs", "-d"),
    as_json: bool = typer.Option(False, "--json", help="Print the full answer trace as JSON."),
) -> None:
    """Ask a generated agent one question."""
    trace = _runtime(run, agent, docs).answer(question)
    if as_json:
        console.print_json(trace.model_dump_json())
    else:
        console.print(trace.answer)
        if trace.citations:
            console.print(f"[dim]sources: {', '.join(trace.citations)}[/dim]")


@app.command()
def evaluate(
    agent: Path = typer.Option(..., "--agent"),
    docs: Path = typer.Option(..., "--docs", "-d"),
    evals: Path = typer.Option(..., "--evals", help="eval_set.json from a factory run."),
    out: Optional[Path] = typer.Option(None, "--out", help="Write the scorecard JSON here."),
) -> None:
    """Score any agent definition (e.g. a hand-written baseline) on a factory eval set."""
    from forgeai.pipeline.judge import evaluate as run_eval
    from forgeai.runtime import AgentRuntime
    from forgeai.schemas import EvalSet
    from forgeai.utils import write_json

    eval_set = EvalSet.model_validate_json(evals.read_text(encoding="utf-8"))
    card = run_eval(AgentRuntime.from_paths(agent, docs), eval_set.cases, iteration=0, label="external")
    for name, m in (("dev", card.dev), ("holdout", card.holdout), ("overall", card.overall)):
        console.print(f"{name:<8} {m.pass_rate:.0%} pass, CRAG {m.crag_score:+.2f} ({m.perfect}P/{m.acceptable}A/{m.missing}M/{m.incorrect}I)")
    console.print(f"failures: {card.by_failure or 'none'}")
    if out:
        write_json(out, card)


@app.command()
def regress(
    run: Path = typer.Option(..., "--run", help="Previous factory output folder."),
    docs: Path = typer.Option(..., "--docs", "-d", help="Changed document folder."),
    out: Path = typer.Option(..., "--out", "-o"),
) -> None:
    """Documents changed: regenerate the agent, re-run the old eval set, report what broke."""
    from forgeai.pipeline.regress import run_regression

    run_regression(run, docs, out, log=lambda m: console.print(m, highlight=False))


@app.command()
def ui() -> None:
    """Launch the Streamlit UI (factory + chat runner + report viewer)."""
    script = Path(__file__).resolve().parent / "ui" / "app.py"
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(script)]))


if __name__ == "__main__":
    app()
