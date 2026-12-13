"""Contradiction detection over grounded research findings.

A contradiction is only recorded when both sides cite real evidence. The agent never
silently picks the convenient story: it keeps both claims, notes which source is stronger,
and lets the policy layer decide whether the conflict needs a human.
"""

from __future__ import annotations

from collections import defaultdict

from ..schemas import (
    EvidenceStance,
    ResearchContradiction,
    ResearchFinding,
    WebEvidenceItem,
)
from .grading import canonical_url

STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "for",
    "to",
    "in",
    "on",
    "at",
    "by",
    "with",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "has",
    "have",
    "had",
    "company",
    "borrower",
    "entity",
}
HIGH_SEVERITY_CONFLICT = "high"
MEDIUM_SEVERITY_CONFLICT = "medium"
TIER_GAP_FOR_RESOLUTION = 2


def detect_contradictions(
    findings: list[ResearchFinding],
    evidence_by_url: dict[str, WebEvidenceItem],
    declared: list[ResearchContradiction] | None = None,
) -> list[ResearchContradiction]:
    """Combine model-declared conflicts with deterministic same-topic conflicts."""
    contradictions = [
        _validated_declared(row, evidence_by_url) for row in (declared or [])
    ]
    contradictions = [row for row in contradictions if row is not None]
    contradictions.extend(_topic_conflicts(findings, evidence_by_url))
    return _dedupe(contradictions)


def contradiction_penalty(contradictions: list[ResearchContradiction]) -> float:
    """Penalty applied by the sufficiency gate; unresolved conflicts cost more."""
    penalty = 0.0
    for row in contradictions:
        if row.resolved:
            penalty += 0.03
        elif row.severity == HIGH_SEVERITY_CONFLICT:
            penalty += 0.15
        else:
            penalty += 0.07
    return round(min(0.5, penalty), 4)


def _topic_conflicts(
    findings: list[ResearchFinding],
    evidence_by_url: dict[str, WebEvidenceItem],
) -> list[ResearchContradiction]:
    grouped: dict[str, list[ResearchFinding]] = defaultdict(list)
    for finding in findings:
        if not finding.citations:
            continue
        grouped[_normalise_topic(finding.topic or finding.category)].append(finding)

    out: list[ResearchContradiction] = []
    for topic, topic_findings in grouped.items():
        risk = [row for row in topic_findings if row.stance == EvidenceStance.RISK]
        positive = [
            row for row in topic_findings if row.stance == EvidenceStance.POSITIVE
        ]
        if not risk or not positive:
            continue
        citations = _unique_citations(risk + positive)
        risk_tier = _best_tier(risk, evidence_by_url)
        positive_tier = _best_tier(positive, evidence_by_url)
        resolved, resolution = _resolution(risk_tier, positive_tier)
        out.append(
            ResearchContradiction(
                topic=topic,
                question_ids=sorted({row.question_id for row in risk + positive}),
                claims=[row.claim for row in risk + positive],
                citations=citations,
                severity=_conflict_severity(risk_tier, positive_tier),
                resolved=resolved,
                resolution=resolution,
            )
        )
    return out


def _validated_declared(
    row: ResearchContradiction,
    evidence_by_url: dict[str, WebEvidenceItem],
) -> ResearchContradiction | None:
    citations = [canonical_url(url) for url in row.citations if canonical_url(url)]
    citations = [url for url in citations if url in evidence_by_url]
    if len(citations) < 2:
        return None
    return row.model_copy(
        update={
            "topic": _normalise_topic(row.topic),
            "citations": citations,
            "severity": row.severity
            if row.severity in ("low", "medium", "high")
            else "medium",
        }
    )


def _conflict_severity(risk_tier: int, positive_tier: int) -> str:
    if min(risk_tier, positive_tier) <= 2:
        return HIGH_SEVERITY_CONFLICT
    return MEDIUM_SEVERITY_CONFLICT


def _resolution(risk_tier: int, positive_tier: int) -> tuple[bool, str]:
    if risk_tier + TIER_GAP_FOR_RESOLUTION <= positive_tier:
        return (
            True,
            "A materially stronger source supports the risk claim; the weaker "
            "conflicting claim is retained for audit.",
        )
    if positive_tier + TIER_GAP_FOR_RESOLUTION <= risk_tier:
        return (
            True,
            "A materially stronger source supports the positive claim; the weaker "
            "conflicting claim is retained for audit.",
        )
    return (
        False,
        "Sources conflict at comparable credibility; both claims are retained and the "
        "case needs human verification.",
    )


def _best_tier(
    findings: list[ResearchFinding], evidence_by_url: dict[str, WebEvidenceItem]
) -> int:
    tiers = [
        evidence_by_url[canonical_url(url)].grade.tier
        for finding in findings
        for url in finding.citations
        if canonical_url(url) in evidence_by_url
    ]
    return min(tiers) if tiers else 4


def _unique_citations(findings: list[ResearchFinding]) -> list[str]:
    return sorted(
        {
            canonical_url(url)
            for finding in findings
            for url in finding.citations
            if canonical_url(url)
        }
    )


def _normalise_topic(topic: str) -> str:
    words = [
        word
        for word in "".join(
            character.lower() if character.isalnum() else " "
            for character in (topic or "general")
        ).split()
        if word not in STOPWORDS
    ]
    return " ".join(words)[:80] or "general"


def _dedupe(contradictions: list[ResearchContradiction]) -> list[ResearchContradiction]:
    seen: set[str] = set()
    out: list[ResearchContradiction] = []
    for row in contradictions:
        key = _normalise_topic(row.topic)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out
