"""Tests for the LangGraph supervisor's routing, checkpoint and approval gate."""

from __future__ import annotations

import uuid

from credit_risk.orchestration import RunContext, resume_workflow, run_workflow
from credit_risk.orchestration import graph as supervisor
from credit_risk.orchestration import nodes as supervisor_nodes
from credit_risk.pipeline import ExtractedPack
from credit_risk.schemas import CreditAssessment


def test_workflow_skips_extraction_without_pdfs(monkeypatch):
    calls: list[str] = []
    _patch_nodes(monkeypatch, calls)
    ctx = RunContext(session=None, version_id=f"test-{uuid.uuid4()}")
    assessment = run_workflow(ctx, pdf_paths=[], enable_web_sentiment=False)
    assert isinstance(assessment, CreditAssessment)
    assert "extract" not in calls
    assert calls[:2] == ["plan", "enrich"]
    assert calls[-1] == "finalize"


def test_workflow_routes_through_extraction_when_pdfs_exist(monkeypatch):
    calls: list[str] = []
    _patch_nodes(monkeypatch, calls)
    ctx = RunContext(session=None, version_id=f"test-{uuid.uuid4()}")
    run_workflow(ctx, pdf_paths=["submission.pdf"], enable_web_sentiment=False)
    assert calls[:3] == ["plan", "extract", "enrich"]


def test_gated_workflow_pauses_and_resumes(monkeypatch):
    calls: list[str] = []
    _patch_nodes(monkeypatch, calls)
    ctx = RunContext(
        session=None,
        version_id=f"test-{uuid.uuid4()}",
        require_human_approval=True,
    )
    assessment = run_workflow(ctx, pdf_paths=[], enable_web_sentiment=False)
    assert isinstance(assessment, CreditAssessment)
    assert "finalize" not in calls
    assert supervisor.is_awaiting_approval(ctx) is True

    resumed = resume_workflow(ctx)
    assert isinstance(resumed, CreditAssessment)
    assert "finalize" in calls
    assert supervisor.is_awaiting_approval(ctx) is False


def _patch_nodes(monkeypatch, calls: list[str]) -> None:
    def plan(state, ctx):
        calls.append("plan")
        return {"route": "extract" if state.get("pdf_paths") else "enrich"}

    def extract(state, ctx):
        calls.append("extract")
        return {"pack": ExtractedPack()}

    def enrich(state, ctx):
        calls.append("enrich")
        return {"research_requested": False}

    def score(state, ctx):
        calls.append("score")
        return {"assessment": CreditAssessment()}

    def assessment_node(name):
        def run(state, ctx):
            calls.append(name)
            return {"assessment": state.get("assessment") or CreditAssessment()}

        return run

    monkeypatch.setattr(supervisor_nodes, "plan_node", plan)
    monkeypatch.setattr(supervisor_nodes, "extract_node", extract)
    monkeypatch.setattr(supervisor_nodes, "enrich_node", enrich)
    monkeypatch.setattr(supervisor_nodes, "score_node", score)
    monkeypatch.setattr(supervisor_nodes, "memo_node", assessment_node("memo"))
    monkeypatch.setattr(supervisor_nodes, "critique_node", assessment_node("critic"))
    monkeypatch.setattr(supervisor_nodes, "policy_node", assessment_node("policy"))
    monkeypatch.setattr(supervisor_nodes, "persist_node", assessment_node("persist"))
    monkeypatch.setattr(supervisor_nodes, "finalize_node", assessment_node("finalize"))
