"""Streamlit UI: run the factory, chat with any produced agent, browse reports."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from forgeai.ingest import load_folder
from forgeai.pipeline.factory import load_run, run_factory
from forgeai.runtime import AgentRuntime

ROOT = Path.cwd()
st.set_page_config(
    page_title="ForgeAI",
    page_icon="⚒️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_BRIEFS = {
    "HR shore staff": (
        "I need an assistant that answers HR policy questions for shore staff at OceanCarrier. "
        "It should help employees understand leave, remote work, expenses, and code of conduct "
        "using only our policy documents. It must refuse legal advice, salary negotiation coaching, "
        "and anything about shipboard crew policies."
    ),
    "Ship spares procurement": (
        "I need a ship-spares procurement assistant for fleet technical buyers. It should look up "
        "parts in our catalogue CSV, summarize supplier lead times and MOQ from supplier sheets, "
        "help with simple quantity×unit-price calculations, and refuse anything about crew HR, "
        "charter party legal interpretation, or placing real purchase orders."
    ),
}


def _runs() -> list[Path]:
    return sorted({p.parent for p in ROOT.rglob("agent_definition.json") if (p.parent / "report.md").exists()})


def _inject_css() -> None:
    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.2rem; max-width: 1100px; }
          .forge-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0ea5e9 140%);
            border-radius: 18px; padding: 1.4rem 1.6rem; color: #f8fafc;
            margin-bottom: 1rem; border: 1px solid rgba(255,255,255,0.08);
          }
          .forge-hero h1 { font-size: 1.85rem; margin: 0 0 0.35rem 0; letter-spacing: -0.02em; }
          .forge-hero p { margin: 0; opacity: 0.9; font-size: 1.02rem; }
          .metric-quiet { color: #64748b; font-size: 0.85rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


_inject_css()
st.markdown(
    '<div class="forge-hero"><h1>ForgeAI</h1>'
    "<p>One paragraph + documents → tested agent, honest scorecard, chat-ready.</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Review day")
    st.caption("Unattended forge uses interviewer defaults (`-y`). Chat any produced `agent_definition.json`.")
    st.markdown("**Demo folders**")
    st.code("demos/hr_policy\ndemos/ship_spares", language=None)
    if st.button("Refresh run list"):
        st.cache_resource.clear()
        st.rerun()

tab_forge, tab_chat, tab_report = st.tabs(["Factory", "Chat runner", "Reports"])

with tab_forge:
    st.markdown("#### Brief")
    sample = st.selectbox("Start from a sample brief (optional)", ["(blank)"] + list(SAMPLE_BRIEFS))
    default_brief = "" if sample == "(blank)" else SAMPLE_BRIEFS[sample]
    brief = st.text_area(
        "One-paragraph brief",
        value=default_brief,
        height=130,
        placeholder="I need an assistant that answers HR policy questions for shore staff...",
        label_visibility="collapsed",
    )
    source = st.radio("Documents", ["Folder path", "Upload files"], horizontal=True)
    docs_dir: Path | None = None
    if source == "Folder path":
        folder = st.text_input("Document folder", value="demos/hr_policy/documents")
        docs_dir = Path(folder) if folder else None
        if docs_dir and not docs_dir.exists():
            st.warning(f"Folder not found: `{docs_dir}`")
    else:
        uploads = st.file_uploader(
            "Upload documents",
            accept_multiple_files=True,
            type=["pdf", "docx", "md", "txt", "csv", "html"],
        )
        if uploads:
            tmp = Path(tempfile.mkdtemp(prefix="forgeai_docs_"))
            for f in uploads:
                (tmp / f.name).write_bytes(f.getbuffer())
            docs_dir = tmp
            st.success(f"Loaded {len(uploads)} file(s) into a temporary folder.")
        else:
            st.info("Upload PDFs, DOCX, Markdown, TXT, CSV, or HTML — or switch to a folder path.")
    out = st.text_input("Output folder", value="runs/ui_run")
    ready = bool(brief.strip() and docs_dir and Path(docs_dir).exists())
    if not ready:
        st.caption("Add a brief and a valid document source to enable Forge.")
    if st.button("Forge agent", type="primary", disabled=not ready):
        log_box = st.empty()
        lines: list[str] = []

        def log(msg: str) -> None:
            lines.append(msg)
            log_box.code("\n".join(lines[-50:]))

        with st.spinner("Running the factory (unattended: interviewer defaults are used)..."):
            try:
                result = run_factory(brief, docs_dir, Path(out), log=log)
            except Exception as exc:  # noqa: BLE001 - surface any failure in the UI
                st.error(f"Factory failed: {exc}")
            else:
                r = result.report
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Holdout pass", f"{r.final_holdout.pass_rate:.0%}", f"CRAG {r.final_holdout.crag_score:+.2f}")
                c2.metric("Dev pass", f"{r.final_dev.pass_rate:.0%}")
                c3.metric("Before opt", f"{r.baseline_overall.pass_rate:.0%}")
                c4.metric("Still failing", str(len(r.remaining_failures)))
                st.success(f"Agent `{result.agent.name}` ready — tools: {', '.join(result.agent.tools) or 'none'}")
                st.markdown((result.out_dir / "report.md").read_text(encoding="utf-8"))

with tab_chat:
    runs = _runs()
    if not runs:
        st.info("No factory runs found yet. Forge an agent first, or open a committed demo under `demos/*/artifacts`.")
    else:
        run = st.selectbox("Agent", runs, format_func=lambda p: str(p.relative_to(ROOT)))

        @st.cache_resource(show_spinner="Loading agent and indexing documents...")
        def runtime_for(path: str) -> AgentRuntime:
            agent, docs_dir = load_run(Path(path))
            return AgentRuntime(agent, load_folder(docs_dir))

        runtime = runtime_for(str(run))
        st.caption(f"{runtime.agent.description} · tools: {', '.join(runtime.agent.tools) or 'none'}")
        suggestions = [
            "What must I refuse to answer?",
            "Summarise one concrete policy figure from the documents.",
        ]
        cols = st.columns(len(suggestions))
        for col, tip in zip(cols, suggestions):
            if col.button(tip, use_container_width=True):
                st.session_state[f"pending::{run}"] = tip
        key = f"history::{run}"
        st.session_state.setdefault(key, [])
        for turn in st.session_state[key]:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])
        question = st.session_state.pop(f"pending::{run}", None) or st.chat_input("Ask the agent")
        if question:
            with st.chat_message("user"):
                st.markdown(question)
            with st.spinner("Thinking…"):
                trace = runtime.answer(question, st.session_state[key])
            with st.chat_message("assistant"):
                st.markdown(trace.answer)
                if trace.data:
                    st.json(trace.data)
                meta = [
                    f"sources: {', '.join(trace.citations)}" if trace.citations else "",
                    "refused" if trace.refused else "answered",
                    f"{trace.seconds:.1f}s",
                ]
                st.caption(" · ".join(m for m in meta if m))
                with st.expander("Trace"):
                    st.json(
                        {
                            "retrieved": [{k: r[k] for k in ("source", "score")} for r in trace.retrieved],
                            "tool_calls": trace.tool_calls,
                            "validator": trace.validator,
                        }
                    )
            st.session_state[key] += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": trace.answer},
            ]

with tab_report:
    runs = _runs()
    if not runs:
        st.info("Reports appear after a factory run. Demo scorecards live under `demos/*/artifacts`.")
    else:
        run = st.selectbox("Run", runs, format_func=lambda p: str(p.relative_to(ROOT)), key="report_run")
        cards = json.loads((run / "scorecards.json").read_text(encoding="utf-8"))
        st.line_chart(
            {
                "dev pass": [c["dev"]["pass_rate"] for c in cards],
                "holdout pass": [c["holdout"]["pass_rate"] for c in cards],
            }
        )
        if (run / "tournament.json").exists():
            tour = json.loads((run / "tournament.json").read_text(encoding="utf-8"))
            st.markdown("**Prompt tournament**")
            st.dataframe(
                [
                    {
                        "style": t.get("style"),
                        "pass": t.get("pass_rate"),
                        "crag": t.get("crag_score"),
                        "winner": t.get("winner"),
                    }
                    for t in tour
                ],
                use_container_width=True,
                hide_index=True,
            )
        st.markdown((run / "report.md").read_text(encoding="utf-8"))
