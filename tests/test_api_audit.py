"""API-contract tests for the research/audit and gated-resume endpoints."""

from __future__ import annotations

import json

import pytest
from fastapi import HTTPException

from credit_risk.api.routes import (
    get_audit_trace,
    get_research_audit,
    resume_assessment,
)
from credit_risk.db.models import AssessmentVersion


def test_research_and_audit_endpoints_expose_persisted_agent_sections(db_session):
    raw = {
        "research": {
            "summary": "One high-severity finding.",
            "sufficiency_score": 0.82,
            "gaps": [],
        },
        "policy": {"requires_human": True, "reasons": ["High-severity fraud finding."]},
        "critique": {"passed": True, "score": 1.0},
        "actions": [{"action": "human_review"}],
        "agent_trace": [{"node": "plan"}, {"node": "finalize"}],
    }
    version = _version(db_session, raw)

    research = get_research_audit(version.id, db_session)
    assert research.research["sufficiency_score"] == 0.82
    assert research.policy["requires_human"] is True
    assert research.agent_trace[-1]["node"] == "finalize"

    audit = get_audit_trace(version.id, db_session)
    assert audit.research["summary"] == "One high-severity finding."
    assert audit.actions == [{"action": "human_review"}]
    assert audit.agent_trace[0]["node"] == "plan"


def test_resume_without_a_checkpoint_returns_conflict(db_session):
    version = _version(db_session, {"agent_trace": []})
    with pytest.raises(HTTPException) as caught:
        resume_assessment(version.id, db_session)
    assert caught.value.status_code == 409


def _version(session, raw):
    version = AssessmentVersion(
        status="awaiting_review",
        company_name="Acme Ltd",
        enable_web_sentiment=True,
        raw_result=raw,
        reasoning=["research complete"],
        requested_by="test",
    )
    assert json.dumps(raw)  # raw_result is JSON-serialisable, as the real snapshot is
    session.add(version)
    session.commit()
    return version
