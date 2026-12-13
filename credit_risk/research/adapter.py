"""Adapt a full research report to the legacy `WebSentimentResult` scoring input.

The scorecard still consumes the same two web factors, so the adapter is the one place
that translates richer research output (findings, source grades, contradictions) into the
existing contract. Nothing here changes a deterministic score; it only supplies evidence
in the shape the scorer already understands.
"""

from __future__ import annotations

from ..schemas import (
    EvidenceStance,
    ResearchReport,
    WebAdverseFinding,
    WebSentimentResult,
)
from .grading import canonical_url

HIGH_MATCH_THRESHOLD = 0.70
MEDIUM_MATCH_THRESHOLD = 0.40
MATERIAL_SEVERITIES = {"medium", "high"}


def to_web_sentiment(report: ResearchReport) -> WebSentimentResult:
    """Translate research findings into the existing web-sentiment contract."""
    risk_findings = [
        finding
        for finding in report.findings
        if finding.stance == EvidenceStance.RISK and finding.citations
    ]
    positive_findings = [
        finding
        for finding in report.findings
        if finding.stance == EvidenceStance.POSITIVE and finding.citations
    ]
    findings = [
        WebAdverseFinding(
            category=finding.category,
            summary=finding.claim,
            severity=finding.severity,
            url=finding.citations[0] if finding.citations else None,
            source_grade=finding.source_grade,
            corroborating_sources=finding.corroborating_sources,
        )
        for finding in _dedupe_findings(risk_findings)
    ]
    return WebSentimentResult(
        seed=report.seed,
        disambiguation_confidence=_disambiguation_confidence(report),
        overall_sentiment=_overall_sentiment(risk_findings, positive_findings),
        sentiment_summary=report.summary,
        adverse_findings=findings,
        positive_highlights=[finding.claim for finding in positive_findings][:8],
        evidence=report.evidence,
        citations=sorted(
            {
                canonical_url(url)
                for finding in report.findings
                for url in finding.citations
                if canonical_url(url)
            }
        ),
        data_gaps=report.gaps,
    )


def _overall_sentiment(risk_findings, positive_findings) -> str:
    material_risk = [
        finding for finding in risk_findings if finding.severity in MATERIAL_SEVERITIES
    ]
    if material_risk and not positive_findings:
        return "negative"
    if material_risk and positive_findings:
        return "mixed"
    if positive_findings and not risk_findings:
        return "positive"
    return "neutral"


def _disambiguation_confidence(report: ResearchReport) -> str:
    cited_urls = {
        canonical_url(url) for finding in report.findings for url in finding.citations
    }
    grades = [
        item.grade for item in report.evidence if canonical_url(item.url) in cited_urls
    ] or [item.grade for item in report.evidence]
    if not grades:
        return "low"
    average_match = sum(grade.match_score for grade in grades) / len(grades)
    if average_match >= HIGH_MATCH_THRESHOLD:
        return "high"
    if average_match >= MEDIUM_MATCH_THRESHOLD:
        return "medium"
    return "low"


def _dedupe_findings(findings):
    seen: set[str] = set()
    out = []
    for finding in findings:
        key = finding.claim.lower().strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(finding)
    return out
