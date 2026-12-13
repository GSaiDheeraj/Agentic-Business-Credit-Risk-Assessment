"""Supervisor nodes for the credit-assessment workflow."""

from __future__ import annotations

import time
from typing import Any

from ..actions import propose_actions
from ..critic import critique_and_revise
from ..logconf import get_logger
from ..memory import load_case_memory
from ..narrative import synthesize_credit_memo
from ..pipeline import (
    ExtractedPack,
    build_assessment,
    enrich_with_market_data,
    extract_documents,
    persist_assessment,
)
from ..policy import evaluate_policy
from ..research.adapter import to_web_sentiment
from ..research.agent import run_research
from ..schemas import AgentStep, CompanySeed, CreditAssessment
from ..status_tracker import set_phase
from .state import AssessmentState, RunContext

_log = get_logger()


def plan_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    has_docs = bool(state.get("pdf_paths"))
    has_ticker = bool((state.get("ticker") or "").strip())
    research_enabled = bool(state.get("enable_web_sentiment"))
    route = "extract" if has_docs else "enrich"
    detail = (
        f"documents={len(state.get('pdf_paths') or [])}, ticker={has_ticker}, "
        f"research={research_enabled}; first step={route}"
    )
    _record(ctx, "plan", start, detail)
    return {"route": route}


def extract_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    pack = extract_documents(
        ctx.session, ctx.version_id, list(state.get("pdf_paths") or [])
    )
    detail = (
        f"indexed {pack.documents_indexed} document(s); "
        f"line_items={len(pack.line_items)}; notes={len(pack.notes)}"
    )
    _record(ctx, "extract_documents", start, detail)
    return {"pack": pack}


def enrich_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    pack = state.get("pack") or ExtractedPack()
    set_phase(
        ctx.version_id,
        "enriching_and_scoring",
        "market data, research, ratios, scorecard",
    )
    enriched = enrich_with_market_data(pack, state.get("ticker") or "")
    resolved_name = (state.get("company_name") or "").strip() or (
        enriched.company.company_name or ""
    ).strip()
    memory = load_case_memory(
        ctx.session, resolved_name, exclude_version_id=ctx.version_id
    )
    research_requested = bool(state.get("enable_web_sentiment")) and bool(resolved_name)
    detail = (
        f"company={resolved_name or '—'}, yfinance_cells={len(enriched.yfinance_items)}, "
        f"research_requested={research_requested}, "
        f"prior_cases={len(memory.prior_cases)}"
    )
    _record(ctx, "enrich_market_data", start, detail)
    return {
        "enriched": enriched,
        "memory": memory,
        "research_requested": research_requested,
        "company_name": resolved_name or state.get("company_name", ""),
    }


def research_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    enriched = state.get("enriched")
    if enriched is None:
        raise RuntimeError("research node requires an enriched pack")
    name = (state.get("company_name") or enriched.company.company_name or "").strip()
    memory = state.get("memory")
    if memory is None:
        memory = load_case_memory(ctx.session, name, exclude_version_id=ctx.version_id)
    if not state.get("research_requested"):
        _record(ctx, "research", start, "skipped: research not requested")
        return {"memory": memory, "research": None}
    seed = CompanySeed(
        company_name=name,
        country=enriched.company.country,
        industry=enriched.company.industry,
        ticker=(state.get("ticker") or "").strip() or None,
        search_region=state.get("search_region"),
    )
    try:
        runner = ctx.research_runner or run_research
        report = runner(
            seed,
            llm=ctx.llm,
            company=enriched.company,
            line_items=enriched.line_items,
            notes=enriched.notes,
            facility=enriched.facility,
            memory=memory,
            budget=ctx.research_budget,
        )
        sentiment = to_web_sentiment(report)
        detail = (
            f"questions={len(report.plan.questions)}, findings={len(report.findings)}, "
            f"contradictions={len(report.contradictions)}, "
            f"sufficiency={report.sufficiency_score:.0%}, queries={report.queries_run}"
        )
        _record(ctx, "research", start, detail)
        return {
            "memory": memory,
            "research": report,
            "web_sentiment": sentiment,
            "research_error": None,
        }
    # Research is optional enrichment; a failure must not abort the credit case.
    except Exception as exc:  # noqa: BLE001
        _log.warning("research node failed: %s: %s", type(exc).__name__, exc)
        _record(ctx, "research", start, f"failed: {type(exc).__name__}: {exc}", "error")
        return {
            "memory": memory,
            "research": None,
            "web_sentiment": None,
            "research_error": f"{type(exc).__name__}: {exc}",
        }


def score_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    enriched = state.get("enriched")
    if enriched is None:
        raise RuntimeError("score node requires an enriched pack")
    assessment = build_assessment(
        enriched,
        web_sentiment=state.get("web_sentiment"),
        research=state.get("research"),
        memory=state.get("memory"),
    )
    detail = (
        f"score={assessment.scorecard.normalized_score}/100, "
        f"grade={assessment.scorecard.grade.value}, "
        f"decision={assessment.scorecard.decision.value}"
    )
    _record(ctx, "score", start, detail)
    return {"assessment": assessment}


def memo_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    assessment = _assessment(state)
    set_phase(ctx.version_id, "writing_memo")
    assessment.memo = synthesize_credit_memo(assessment)
    _record(ctx, "write_memo", start, f"{len(assessment.memo.key_risks)} key risk(s)")
    return {"assessment": assessment}


def critique_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    assessment = _assessment(state)
    critique = critique_and_revise(assessment, llm=ctx.llm)
    assessment.critique = critique
    detail = (
        f"passed={critique.passed}, score={critique.score:.0%}, "
        f"attempts={critique.attempts}, issues={len(critique.issues)}"
    )
    _record(ctx, "critic", start, detail, "ok" if critique.passed else "warning")
    return {"assessment": assessment}


def policy_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    assessment = _assessment(state)
    policy = evaluate_policy(
        assessment,
        research_requested=bool(state.get("research_requested")),
    )
    assessment.policy = policy
    assessment.actions = propose_actions(assessment)
    detail = (
        f"requires_human={policy.requires_human}, "
        f"reasons={len(policy.reasons)}, actions={len(assessment.actions)}"
    )
    _record(ctx, "policy", start, detail)
    return {"assessment": assessment}


def persist_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    assessment = _assessment(state)
    persist_assessment(ctx.session, ctx.version_id, assessment)
    _record(ctx, "persist", start, "child rows persisted")
    assessment.agent_trace = list(ctx.trace)
    return {"assessment": assessment}


def finalize_node(state: AssessmentState, ctx: RunContext) -> dict[str, Any]:
    start = time.perf_counter()
    assessment = _assessment(state)
    previous_trace = list(assessment.agent_trace)
    _record(ctx, "finalize", start, "workflow complete")
    new_steps = list(ctx.trace)
    if new_steps[: len(previous_trace)] == previous_trace:
        # Non-gated runs share one ctx.trace list with the snapshot taken at persist.
        new_steps = new_steps[len(previous_trace) :]
    assessment.agent_trace = previous_trace + new_steps
    return {"assessment": assessment}


def _assessment(state: AssessmentState) -> CreditAssessment:
    assessment = state.get("assessment")
    if assessment is None:
        raise RuntimeError("workflow node requires a scored assessment")
    return assessment


def _record(
    ctx: RunContext,
    node: str,
    start: float,
    detail: str,
    status: str = "ok",
) -> None:
    ctx.trace.append(
        AgentStep(
            node=node,
            status=status,
            detail=detail,
            elapsed_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )
    )
