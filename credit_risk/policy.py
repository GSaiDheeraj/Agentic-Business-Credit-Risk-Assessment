"""Deterministic autonomy boundary for a credit case.

The model may research, explain, and recommend. It may not disburse, override a hard
stop, or turn an unresolved contradiction into an automatic approval. This module is the
single place that answers: what may the agent do on its own for THIS case?
"""

from __future__ import annotations

from .schemas import (
    CreditAssessment,
    EvidenceStance,
    LendingDecision,
    PolicyDecision,
    ResearchReport,
    RiskBand,
)

POLICY_VERSION = "2026.1"
AUTONOMY_LEVEL = "L3_conditional"
MIN_RESEARCH_SUFFICIENCY = 0.70
HIGH_RISK_CATEGORIES = {"sanctions", "insolvency", "default", "fraud"}

PROHIBITED_ACTIONS = [
    "disburse_funds",
    "override_deterministic_grade",
    "clear_hard_stop",
    "ignore_unresolved_contradiction",
]


def evaluate_policy(
    assessment: CreditAssessment,
    *,
    research_requested: bool = False,
) -> PolicyDecision:
    """Return the autonomy decision for one scored, memo-reviewed case."""
    scorecard = assessment.scorecard
    reasons: list[str] = []
    allowed: list[str] = []

    if scorecard.hard_stop_reason:
        reasons.append(f"Hard stop: {scorecard.hard_stop_reason}")
    if scorecard.decision == LendingDecision.DECLINE:
        reasons.append("Deterministic decision is decline.")
    if scorecard.decision == LendingDecision.REFER_CREDIT_COMMITTEE:
        reasons.append("Deterministic decision is refer to credit committee.")
    if scorecard.band in (
        RiskBand.SUB_INVESTMENT_GRADE,
        RiskBand.SPECULATIVE,
        RiskBand.DISTRESSED,
        RiskBand.DEFAULT,
    ):
        reasons.append(f"Risk band is {scorecard.band.value}; non-investment grade.")
    if assessment.benchmark.material_gaps:
        reasons.append(
            f"{len(assessment.benchmark.material_gaps)} material sector gap(s) remain."
        )
    if assessment.critique is not None and not assessment.critique.passed:
        reasons.append("Memo critic found unresolved issues.")

    research = assessment.research
    if research_requested:
        if research is None:
            reasons.append("Research was requested but produced no report.")
        else:
            reasons.extend(_research_reasons(research))

    if assessment.facility.amount is None:
        reasons.append("Requested facility amount is missing.")

    if not reasons:
        allowed.extend(
            ["approve_with_conditions", "request_documents", "refer_to_committee"]
        )
        return PolicyDecision(
            policy_version=POLICY_VERSION,
            autonomy_level=AUTONOMY_LEVEL,
            requires_human=False,
            reasons=[
                "No blocking policy condition found; the recommendation may proceed."
            ],
            blocked_actions=PROHIBITED_ACTIONS,
            allowed_actions=allowed,
            research_sufficiency=research.sufficiency_score if research else None,
        )

    if assessment.benchmark.material_gaps or (research and research.gaps):
        allowed.append("request_documents")
    if scorecard.decision in (
        LendingDecision.REFER_CREDIT_COMMITTEE,
        LendingDecision.DECLINE,
    ):
        allowed.append("refer_to_committee")
    if scorecard.decision == LendingDecision.APPROVE_WITH_CONDITIONS:
        allowed.append("approve_with_conditions")
    return PolicyDecision(
        policy_version=POLICY_VERSION,
        autonomy_level=AUTONOMY_LEVEL,
        requires_human=True,
        reasons=list(dict.fromkeys(reasons)),
        blocked_actions=PROHIBITED_ACTIONS,
        allowed_actions=sorted(set(allowed)),
        research_sufficiency=research.sufficiency_score if research else None,
    )


def _research_reasons(research: ResearchReport) -> list[str]:
    reasons: list[str] = []
    if research.sufficiency_score < MIN_RESEARCH_SUFFICIENCY:
        reasons.append(
            f"Research sufficiency is {research.sufficiency_score:.0%}, below the "
            f"{MIN_RESEARCH_SUFFICIENCY:.0%} policy floor."
        )
    if research.degraded:
        reasons.append("Research was degraded by a tool or model failure.")
    for row in research.contradictions:
        if not row.resolved and row.severity == "high":
            reasons.append(f"Unresolved high-severity contradiction: {row.topic}.")
    for finding in research.findings:
        if finding.stance != EvidenceStance.RISK:
            continue
        if finding.severity == "high" or finding.category in HIGH_RISK_CATEGORIES:
            reasons.append(
                f"{finding.severity.capitalize()}-severity {finding.category} finding "
                "requires human review."
            )
    return reasons
