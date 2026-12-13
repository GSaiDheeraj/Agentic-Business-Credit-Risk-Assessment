"""Episodic case memory from earlier assessment versions.

A credit analyst does not start from zero on a repeat borrower. The same is true here:
prior grades, decisions, research gaps, and reviewer actions are loaded into the planner
and the critic so the agent asks what changed instead of repeating the last run.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from .db.models import AssessmentVersion
from .logconf import get_logger
from .schemas import CaseMemory, CreditAssessment, PriorCase

_log = get_logger()

DEFAULT_MEMORY_CASES = 5
MAX_SUMMARY_CHARS = 1200


def load_case_memory(
    session: Session,
    company_name: str | None,
    *,
    exclude_version_id: str | None = None,
    limit: int = DEFAULT_MEMORY_CASES,
) -> CaseMemory:
    """Load compact memories of earlier versions for the same borrower."""
    if not company_name or not company_name.strip():
        return CaseMemory()
    stmt = (
        select(AssessmentVersion)
        .where(AssessmentVersion.company_name.ilike(f"%{company_name.strip()}%"))
        .order_by(AssessmentVersion.requested_at.desc())
        .limit(limit + 1)
    )
    versions = session.scalars(stmt).all()
    prior_cases = [
        _to_prior_case(version)
        for version in versions
        if version.id != exclude_version_id and version.raw_result is not None
    ][:limit]
    return CaseMemory(
        prior_cases=prior_cases,
        summary=_summarise(prior_cases),
    )


def _to_prior_case(version: AssessmentVersion) -> PriorCase:
    assessment = _assessment(version)
    memo_risks = list(assessment.memo.key_risks) if assessment else []
    research_gaps = (
        list(assessment.research.gaps) if assessment and assessment.research else []
    )
    review_actions = [
        f"{review.action} by {review.reviewer}"
        + (f": {review.reason}" if review.reason else "")
        + (
            f" (corrected: {', '.join(sorted(review.corrected_fields))})"
            if review.corrected_fields
            else ""
        )
        for review in version.reviews
    ]
    return PriorCase(
        version_id=version.id,
        requested_at=version.requested_at,
        grade=version.grade,
        decision=version.decision,
        key_risks=memo_risks[:8],
        research_gaps=research_gaps[:8],
        review_actions=review_actions[:8],
    )


def _assessment(version: AssessmentVersion) -> CreditAssessment | None:
    try:
        return CreditAssessment.model_validate(version.raw_result)
    except (ValueError, TypeError) as exc:
        _log.debug("memory: unreadable prior version %s: %s", version.id, exc)
        return None


def _summarise(prior_cases: list[PriorCase]) -> str:
    if not prior_cases:
        return ""
    lines = []
    for case in prior_cases:
        date = (
            case.requested_at.date().isoformat()
            if case.requested_at
            else "unknown date"
        )
        lines.append(
            f"- {date}: grade={case.grade or '—'}, decision={case.decision or '—'}; "
            f"risks={'; '.join(case.key_risks[:3]) or 'none'}; "
            f"gaps={'; '.join(case.research_gaps[:3]) or 'none'}"
        )
    return "\n".join(lines)[:MAX_SUMMARY_CHARS]
