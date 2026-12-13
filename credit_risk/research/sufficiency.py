"""The stop rule for research: are the mandatory questions answered well enough?

Without an explicit sufficiency gate a research agent either stops after one search or
searches forever. This gate is deterministic: mandatory coverage, weighted coverage,
citation coverage, source quality, and unresolved contradictions. The model cannot talk
its way past it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..schemas import (
    ResearchContradiction,
    ResearchFinding,
    ResearchPlan,
    ResearchQuestionStatus,
    WebEvidenceItem,
)
from .contradictions import contradiction_penalty
from .grading import canonical_url

DEFAULT_SUFFICIENCY_THRESHOLD = 0.70
MAX_GAP_LINES = 20
STATUS_SCORES = {
    ResearchQuestionStatus.ANSWERED: 1.0,
    ResearchQuestionStatus.PARTIAL: 0.6,
    ResearchQuestionStatus.UNANSWERED: 0.0,
    ResearchQuestionStatus.OPEN: 0.0,
}
GRADE_SCORES = {"high": 1.0, "medium": 0.7, "low": 0.35}


@dataclass
class SufficiencyResult:
    sufficient: bool
    score: float
    mandatory_coverage: float
    weighted_coverage: float
    citation_coverage: float
    source_quality: float
    gaps: list[str] = field(default_factory=list)
    weak_question_ids: list[str] = field(default_factory=list)


def evaluate_sufficiency(
    plan: ResearchPlan,
    findings: list[ResearchFinding],
    contradictions: list[ResearchContradiction],
    evidence_by_url: dict[str, WebEvidenceItem],
    *,
    threshold: float = DEFAULT_SUFFICIENCY_THRESHOLD,
) -> SufficiencyResult:
    """Compute the research stop score and the questions still worth another pass."""
    mandatory = [question for question in plan.questions if question.mandatory]
    mandatory_coverage = _mean(
        [STATUS_SCORES[question.status] for question in mandatory]
    )
    weighted_coverage = _weighted_status_coverage(plan)
    citation_coverage = _citation_coverage(findings)
    source_quality = _source_quality(findings, evidence_by_url)
    penalty = contradiction_penalty(contradictions)
    score = round(
        max(
            0.0,
            min(
                1.0,
                0.45 * mandatory_coverage
                + 0.25 * weighted_coverage
                + 0.15 * citation_coverage
                + 0.15 * source_quality
                - penalty,
            ),
        ),
        4,
    )
    weak = [
        question.id
        for question in plan.questions
        if question.status
        in (ResearchQuestionStatus.OPEN, ResearchQuestionStatus.UNANSWERED)
        or (
            question.status == ResearchQuestionStatus.PARTIAL
            and question.confidence == "low"
        )
    ]
    gaps = _build_gaps(plan, contradictions)
    mandatory_unanswered = any(
        question.status == ResearchQuestionStatus.UNANSWERED for question in mandatory
    )
    sufficient = (
        score >= threshold and mandatory_coverage >= 0.80 and not mandatory_unanswered
    )
    return SufficiencyResult(
        sufficient=sufficient,
        score=score,
        mandatory_coverage=round(mandatory_coverage, 4),
        weighted_coverage=round(weighted_coverage, 4),
        citation_coverage=round(citation_coverage, 4),
        source_quality=round(source_quality, 4),
        gaps=gaps,
        weak_question_ids=weak,
    )


def _weighted_status_coverage(plan: ResearchPlan) -> float:
    total_weight = sum(question.weight for question in plan.questions)
    if total_weight <= 0:
        return 0.0
    weighted = sum(
        question.weight * STATUS_SCORES[question.status] for question in plan.questions
    )
    return weighted / total_weight


def _citation_coverage(findings: list[ResearchFinding]) -> float:
    if not findings:
        return 0.5
    cited = sum(1 for finding in findings if finding.citations)
    return cited / len(findings)


def _source_quality(
    findings: list[ResearchFinding],
    evidence_by_url: dict[str, WebEvidenceItem],
) -> float:
    scores: list[float] = []
    for finding in findings:
        for url in finding.citations:
            evidence = evidence_by_url.get(canonical_url(url))
            if evidence is not None:
                scores.append(GRADE_SCORES.get(evidence.grade.credibility, 0.35))
    return _mean(scores) if scores else 0.0


def _build_gaps(
    plan: ResearchPlan,
    contradictions: list[ResearchContradiction],
) -> list[str]:
    gaps = [
        f"{question.id}: {question.status.value}"
        + (f" ({question.answer[:120]})" if question.answer else "")
        for question in plan.questions
        if question.status
        in (
            ResearchQuestionStatus.UNANSWERED,
            ResearchQuestionStatus.PARTIAL,
            ResearchQuestionStatus.OPEN,
        )
    ]
    gaps.extend(
        f"contradiction[{row.topic}]: {row.resolution or 'unresolved'}"
        for row in contradictions
        if not row.resolved
    )
    return gaps[:MAX_GAP_LINES]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
