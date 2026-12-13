"""Critic loop for the generated credit memo.

The narrator is not the last line of defence. This deterministic critic checks the memo
against the authoritative facts: are the grade and decision stated, is every number
traceable to a computed value, is a hard stop acknowledged, and are high-severity research
findings actually reflected in the risks? A failing memo is regenerated once with the
critique attached, then re-checked.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from .logconf import get_logger
from .narrative import synthesize_credit_memo
from .ratios import UNIT_MULTIPLIERS
from .schemas import (
    CreditAssessment,
    Critique,
    CritiqueIssue,
    EvidenceStance,
    LendingDecision,
)

_log = get_logger()

MAX_MEMO_ATTEMPTS = 2
PASS_SCORE = 0.70
SEVERITY_PENALTY = {"high": 0.30, "medium": 0.10, "low": 0.03}
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
YEAR_MIN = 1900
YEAR_MAX = 2100
SMALL_INTEGER = 12
RELATIVE_TOLERANCE = 0.02
ABSOLUTE_TOLERANCE = 0.01
APPROVAL_PHRASES = ("recommend approval", "approve the facility", "approve the loan")
DECLINE_PHRASES = ("recommend decline", "decline the facility", "decline the loan")


def critique_assessment(assessment: CreditAssessment, *, attempt: int = 1) -> Critique:
    """Run all deterministic memo checks and return a scored critique."""
    issues: list[CritiqueIssue] = []
    memo = assessment.memo
    if not memo.executive_summary.strip():
        issues.append(
            CritiqueIssue(
                rule="memo.missing_summary",
                severity="high",
                detail="Executive summary is empty.",
            )
        )
    if not memo.financial_analysis.strip():
        issues.append(
            CritiqueIssue(
                rule="memo.missing_analysis",
                severity="high",
                detail="Financial analysis is empty.",
            )
        )
    text = _memo_text(assessment)
    issues.extend(_numeric_issues(assessment))
    issues.extend(_decision_issues(assessment, text))
    issues.extend(_hard_stop_issues(assessment, text))
    issues.extend(_research_issues(assessment, text))
    score = round(
        max(0.0, 1.0 - sum(SEVERITY_PENALTY[issue.severity] for issue in issues)), 4
    )
    passed = (
        not any(issue.severity == "high" for issue in issues) and score >= PASS_SCORE
    )
    return Critique(passed=passed, score=score, issues=issues, attempts=attempt)


def critique_and_revise(
    assessment: CreditAssessment,
    *,
    llm: Any | None = None,
    max_attempts: int = MAX_MEMO_ATTEMPTS,
    rewrite: Callable[[CreditAssessment, Critique], Any] | None = None,
) -> Critique:
    """Critique the memo; if it fails and an LLM is available, rewrite and re-check once."""
    critique = critique_assessment(assessment, attempt=1)
    if critique.passed or llm is None or max_attempts <= 1:
        return critique
    rewrite_fn = rewrite or (
        lambda current, feedback: synthesize_credit_memo(current, critique=feedback)
    )
    original_memo = assessment.memo
    try:
        assessment.memo = rewrite_fn(assessment, critique)
    except Exception as exc:  # noqa: BLE001 — a failed rewrite keeps the original memo
        _log.warning("memo rewrite failed: %s: %s", type(exc).__name__, exc)
        assessment.memo = original_memo
        return critique
    revised = critique_assessment(assessment, attempt=2)
    if revised.score < critique.score:
        assessment.memo = original_memo
        return critique
    return revised


def _memo_text(assessment: CreditAssessment) -> str:
    memo = assessment.memo
    return " ".join(
        [
            memo.executive_summary,
            memo.financial_analysis,
            " ".join(memo.key_strengths),
            " ".join(memo.key_risks),
            " ".join(memo.mitigants),
            " ".join(memo.recommended_covenants),
            " ".join(memo.monitoring_triggers),
        ]
    ).lower()


def _numeric_issues(assessment: CreditAssessment) -> list[CritiqueIssue]:
    text = _memo_text(assessment)
    allowed = _allowed_numbers(assessment)
    issues: list[CritiqueIssue] = []
    for raw in NUMBER_RE.findall(text):
        value = _parse_number(raw)
        if value is None or _ignore_number(value, raw):
            continue
        if not _is_supported(value, allowed):
            issues.append(
                CritiqueIssue(
                    rule="memo.unsupported_number",
                    severity="high",
                    detail=f"Memo states {raw!r}, which is not traceable to a computed fact.",
                )
            )
    return issues


def _allowed_numbers(assessment: CreditAssessment) -> list[float]:
    values: list[float] = [
        assessment.scorecard.normalized_score,
        assessment.scorecard.probability_of_default,
        assessment.scorecard.probability_of_default * 100.0,
        assessment.scorecard.loss_given_default,
        assessment.scorecard.loss_given_default * 100.0,
        assessment.scorecard.expected_loss_pct,
        assessment.scorecard.expected_loss_pct * 100.0,
    ]
    for period in assessment.ratios_by_period:
        values.extend(
            ratio.value for ratio in period.ratios.values() if ratio.value is not None
        )
        values.extend(
            ratio.value * 100.0
            for ratio in period.ratios.values()
            if ratio.value is not None
        )
    for item in assessment.line_items:
        if item.value is None or item.standardised_label.value == "other":
            continue
        values.append(item.value)
        values.append(item.value * UNIT_MULTIPLIERS.get(item.unit, 1.0))
        values.append(item.value * UNIT_MULTIPLIERS.get(item.unit, 1.0) / 1_000_000.0)
    if assessment.facility.amount is not None:
        values.append(assessment.facility.amount)
    values.extend(_period_years(assessment.periods))
    return [value for value in values if value is not None]


def _period_years(periods: list[str]) -> list[float]:
    years = []
    for period in periods:
        match = re.search(r"(\d{4})", period)
        if match:
            years.append(float(match.group(1)))
    return years


def _parse_number(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def _ignore_number(value: float, raw: str) -> bool:
    if YEAR_MIN <= value <= YEAR_MAX and "." not in raw:
        return True
    if value.is_integer() and abs(value) <= SMALL_INTEGER and "." not in raw:
        return True
    return False


def _is_supported(value: float, allowed: list[float]) -> bool:
    for candidate in allowed:
        tolerance = max(ABSOLUTE_TOLERANCE, abs(candidate) * RELATIVE_TOLERANCE)
        if abs(value - candidate) <= tolerance:
            return True
    return False


def _decision_issues(assessment: CreditAssessment, text: str) -> list[CritiqueIssue]:
    decision = assessment.scorecard.decision
    issues: list[CritiqueIssue] = []
    decision_phrase = decision.value.replace("_", " ").lower()
    decision_variants = {decision.value.lower(), decision_phrase}
    if not any(variant in text for variant in decision_variants):
        issues.append(
            CritiqueIssue(
                rule="memo.decision_not_stated",
                severity="medium",
                detail=f"Memo does not state the deterministic decision ({decision_phrase}).",
            )
        )
    grade = assessment.scorecard.grade.value.lower()
    grade_anchored = re.search(
        rf"\b(?:grade|rating|rated)\s+(?:of\s+)?{re.escape(grade)}\b", text
    )
    grade_standalone = len(grade) > 1 and re.search(rf"\b{re.escape(grade)}\b", text)
    if not (grade_anchored or grade_standalone):
        issues.append(
            CritiqueIssue(
                rule="memo.grade_not_stated",
                severity="medium",
                detail=f"Memo does not state the deterministic grade ({grade.upper()}).",
            )
        )
    if decision == LendingDecision.DECLINE and any(
        phrase in text for phrase in APPROVAL_PHRASES
    ):
        issues.append(
            CritiqueIssue(
                rule="memo.decision_contradiction",
                severity="high",
                detail="Memo recommends approval while the deterministic decision is decline.",
            )
        )
    if decision != LendingDecision.DECLINE and any(
        phrase in text for phrase in DECLINE_PHRASES
    ):
        issues.append(
            CritiqueIssue(
                rule="memo.decision_contradiction",
                severity="high",
                detail="Memo recommends decline while the deterministic decision is not decline.",
            )
        )
    return issues


def _hard_stop_issues(assessment: CreditAssessment, text: str) -> list[CritiqueIssue]:
    reason = assessment.scorecard.hard_stop_reason
    if not reason:
        return []
    acknowledged = any(
        term in text
        for term in ("hard stop", "decline", "disclaimer", "adverse", "going concern")
    )
    if acknowledged:
        return []
    return [
        CritiqueIssue(
            rule="memo.hard_stop_ignored",
            severity="high",
            detail=f"Memo does not acknowledge the hard stop: {reason}",
        )
    ]


def _research_issues(assessment: CreditAssessment, text: str) -> list[CritiqueIssue]:
    research = assessment.research
    if research is None:
        return []
    issues: list[CritiqueIssue] = []
    risks = " ".join(assessment.memo.key_risks).lower()
    for finding in research.findings:
        if (
            finding.stance == EvidenceStance.RISK
            and finding.severity == "high"
            and finding.category not in risks
        ):
            issues.append(
                CritiqueIssue(
                    rule="memo.research_finding_omitted",
                    severity="high",
                    detail=f"High-severity {finding.category} finding is absent from key risks.",
                )
            )
    for contradiction in research.contradictions:
        if (
            not contradiction.resolved
            and contradiction.severity == "high"
            and "contradiction" not in text
            and contradiction.topic not in text
        ):
            issues.append(
                CritiqueIssue(
                    rule="memo.contradiction_omitted",
                    severity="high",
                    detail=f"Unresolved contradiction ({contradiction.topic}) is not disclosed.",
                )
            )
    if research.degraded and "research" not in text:
        issues.append(
            CritiqueIssue(
                rule="memo.research_degraded",
                severity="medium",
                detail="Research was degraded but the memo does not say so.",
            )
        )
    return issues
