"""Groundability topic hygiene."""

from forgeai.pipeline.intake import _clean_topic, apply_groundability
from forgeai.schemas import GroundabilityFinding, RequirementsDoc


def test_clean_topic_strips_ellipsis_noise():
    assert _clean_topic("...leave policy...") == "leave policy"
    assert _clean_topic("  remote work  ") == "remote work"


def test_apply_groundability_moves_true_blocking_to_refuse():
    req = RequirementsDoc(
        brief="hr",
        scope="hr",
        audience="staff",
        tone="clear",
        must_answer_topics=["leave", "live stock price"],
        must_refuse_topics=["legal advice"],
    )
    findings = [
        GroundabilityFinding(topic="leave", status="supported", reason="ok", evidence=[{"source": "leave.pdf", "quote": "22 days"}]),
        GroundabilityFinding(topic="live stock price", status="needs_live_data", reason="needs market feed"),
    ]
    out = apply_groundability(req, findings)
    assert "leave" in [t.lower() for t in out.must_answer_topics]
    assert "live stock price" not in [t.lower() for t in out.must_answer_topics]
    assert any("stock" in t.lower() for t in out.must_refuse_topics)
    assert "legal advice" in out.must_refuse_topics
