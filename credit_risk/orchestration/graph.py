"""LangGraph supervisor for a credit assessment.

The graph is deliberately small but not linear: the planner skips extraction when there
are no PDFs, skips research when it is disabled or the borrower is unidentified, runs the
critic loop after the memo, and stops at the policy boundary. A checkpointer keeps the
state addressable by version id; gated runs pause before `finalize` for human approval.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from ..logconf import get_logger
from . import nodes
from .state import AssessmentState, RunContext

_log = get_logger()

_CHECKPOINTER = MemorySaver()
_THREAD_PREFIX = "credit-assessment:"


def run_workflow(
    ctx: RunContext,
    *,
    pdf_paths: list[str],
    company_name: str = "",
    ticker: str = "",
    search_region: str | None = None,
    enable_web_sentiment: bool = True,
):
    """Execute one assessment workflow and return the final assessment."""
    graph = _compile(ctx)
    initial: AssessmentState = {
        "pdf_paths": list(pdf_paths),
        "company_name": company_name,
        "ticker": ticker,
        "search_region": search_region,
        "enable_web_sentiment": enable_web_sentiment,
    }
    try:
        result = graph.invoke(initial, config=_config(ctx))
    except Exception:
        _release(ctx)
        raise
    assessment = result.get("assessment")
    if assessment is None:
        _release(ctx)
        raise RuntimeError("assessment workflow finished without an assessment")
    if not ctx.require_human_approval:
        _release(ctx)
    return assessment


def resume_workflow(ctx: RunContext):
    """Resume a gated workflow that paused before finalization."""
    graph = _compile(ctx)
    try:
        result = graph.invoke(None, config=_config(ctx))
    except Exception:
        _release(ctx)
        raise
    assessment = result.get("assessment")
    if assessment is None:
        raise RuntimeError("assessment workflow resumed without an assessment")
    _release(ctx)
    return assessment


def is_awaiting_approval(ctx: RunContext) -> bool:
    """Whether a gated checkpoint exists and still has a pending node."""
    snapshot = _compile(ctx).get_state(_config(ctx))
    return bool(snapshot.next)


def _compile(ctx: RunContext):
    workflow = StateGraph(AssessmentState)
    workflow.add_node("plan", _node(nodes.plan_node, ctx))
    workflow.add_node("extract_documents", _node(nodes.extract_node, ctx))
    workflow.add_node("enrich_market_data", _node(nodes.enrich_node, ctx))
    workflow.add_node("research", _node(nodes.research_node, ctx))
    workflow.add_node("score", _node(nodes.score_node, ctx))
    workflow.add_node("write_memo", _node(nodes.memo_node, ctx))
    workflow.add_node("critic", _node(nodes.critique_node, ctx))
    workflow.add_node("policy", _node(nodes.policy_node, ctx))
    workflow.add_node("persist", _node(nodes.persist_node, ctx))
    workflow.add_node("finalize", _node(nodes.finalize_node, ctx))

    workflow.set_entry_point("plan")
    workflow.add_conditional_edges(
        "plan",
        _route_after_plan,
        {"extract": "extract_documents", "enrich": "enrich_market_data"},
    )
    workflow.add_edge("extract_documents", "enrich_market_data")
    workflow.add_conditional_edges(
        "enrich_market_data",
        _route_after_enrich,
        {"research": "research", "score": "score"},
    )
    workflow.add_edge("research", "score")
    workflow.add_edge("score", "write_memo")
    workflow.add_edge("write_memo", "critic")
    workflow.add_edge("critic", "policy")
    workflow.add_edge("policy", "persist")
    workflow.add_edge("persist", "finalize")
    workflow.add_edge("finalize", END)

    interrupt_before = ["finalize"] if ctx.require_human_approval else None
    return workflow.compile(
        checkpointer=_CHECKPOINTER,
        interrupt_before=interrupt_before,
    )


def _route_after_plan(state: AssessmentState) -> str:
    return "extract" if state.get("pdf_paths") else "enrich"


def _route_after_enrich(state: AssessmentState) -> str:
    return "research" if state.get("research_requested") else "score"


def _node(fn, ctx: RunContext):
    def wrapped(state: AssessmentState) -> dict[str, Any]:
        return fn(state, ctx)

    return wrapped


def _config(ctx: RunContext) -> dict[str, Any]:
    return {"configurable": {"thread_id": _thread_id(ctx)}}


def _thread_id(ctx: RunContext) -> str:
    return f"{_THREAD_PREFIX}{ctx.version_id}"


def _release(ctx: RunContext) -> None:
    """Drop the in-memory checkpoint once the run can no longer be resumed."""
    try:
        _CHECKPOINTER.delete_thread(_thread_id(ctx))
    except Exception as exc:  # noqa: BLE001 — cleanup must never fail the assessment
        _log.debug("checkpoint cleanup failed for %s: %s", ctx.version_id, exc)
