"""Action proposals that sit between an agent recommendation and a bank process.

These are deliberately inert records, not side effects: the workflow can propose
"request these documents" or "refer to committee", but a human or a downstream workflow
must execute it. That keeps the agent's autonomy L3 (recommend, with named actions)
rather than an unbounded actor in a regulated process.
"""

from __future__ import annotations

from datetime import datetime, timezone

from .schemas import AgentAction, CreditAssessment, LendingDecision

MAX_DOCUMENT_REQUESTS = 8


def propose_actions(assessment: CreditAssessment) -> list[AgentAction]:
    """Derive the concrete follow-up actions implied by the assessment and policy."""
    actions: list[AgentAction] = [_human_review(assessment)]
    if assessment.research is not None and assessment.research.degraded:
        actions.append(_rerun_research(assessment))
    if assessment.benchmark.material_gaps:
        actions.append(_request_documents(assessment))
    if assessment.research is not None and assessment.research.gaps:
        actions.append(_request_research_items(assessment))
    if assessment.research is not None:
        unresolved = [
            contradiction
            for contradiction in assessment.research.contradictions
            if not contradiction.resolved
        ]
        if unresolved:
            actions.append(_resolve_contradictions(unresolved))
    if assessment.scorecard.decision in (
        LendingDecision.REFER_CREDIT_COMMITTEE,
        LendingDecision.DECLINE,
    ):
        actions.append(_refer_to_committee(assessment))
    if assessment.scorecard.decision == LendingDecision.APPROVE_WITH_CONDITIONS:
        actions.append(_apply_conditions(assessment))
    return actions


def _human_review(assessment: CreditAssessment) -> AgentAction:
    reason = (
        "Policy requires human sign-off."
        if assessment.policy and assessment.policy.requires_human
        else "Monitoring sign-off before the recommendation is acted on."
    )
    return AgentAction(
        action="human_review",
        reason=reason,
        payload={"grade": assessment.scorecard.grade.value},
        created_at=datetime.now(timezone.utc),
    )


def _rerun_research(assessment: CreditAssessment) -> AgentAction:
    return AgentAction(
        action="rerun_research",
        reason="A search, page-read, or research-model failure degraded coverage.",
        payload={"gaps": assessment.research.gaps[:MAX_DOCUMENT_REQUESTS]},
        created_at=datetime.now(timezone.utc),
    )


def _request_documents(assessment: CreditAssessment) -> AgentAction:
    return AgentAction(
        action="request_documents",
        reason="Material benchmark gaps remain in the submission pack.",
        payload={"items": assessment.benchmark.material_gaps[:MAX_DOCUMENT_REQUESTS]},
        created_at=datetime.now(timezone.utc),
    )


def _request_research_items(assessment: CreditAssessment) -> AgentAction:
    return AgentAction(
        action="request_research_clarification",
        reason="Research left mandatory or material questions unresolved.",
        payload={"gaps": assessment.research.gaps[:MAX_DOCUMENT_REQUESTS]},
        created_at=datetime.now(timezone.utc),
    )


def _resolve_contradictions(contradictions) -> AgentAction:
    return AgentAction(
        action="resolve_contradictions",
        reason="Conflicting public claims need analyst verification.",
        payload={
            "topics": [row.topic for row in contradictions[:MAX_DOCUMENT_REQUESTS]],
            "citations": sorted(
                {url for row in contradictions for url in row.citations}
            )[:MAX_DOCUMENT_REQUESTS],
        },
        created_at=datetime.now(timezone.utc),
    )


def _refer_to_committee(assessment: CreditAssessment) -> AgentAction:
    return AgentAction(
        action="refer_to_committee",
        reason=f"Deterministic decision is {assessment.scorecard.decision.value}.",
        payload={
            "grade": assessment.scorecard.grade.value,
            "hard_stop": assessment.scorecard.hard_stop_reason,
        },
        created_at=datetime.now(timezone.utc),
    )


def _apply_conditions(assessment: CreditAssessment) -> AgentAction:
    return AgentAction(
        action="apply_conditions",
        reason="Deterministic decision is approve-with-conditions.",
        payload={"conditions": assessment.scorecard.conditions},
        created_at=datetime.now(timezone.utc),
    )
