"""Evaluation harness for credit assessments and research runs.

This is a regression gate, not a benchmark: each case states the grade and decision the
deterministic engine must produce, plus the minimum research quality the case needs. The
harness then checks citation coverage, source quality, contradiction handling, critic
status, and the policy boundary. It is deliberately cheap and offline so it can run in CI.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schemas import (
    CreditAssessment,
    EvidenceStance,
    LendingDecision,
    RatingGrade,
    ResearchQuestionStatus,
)


@dataclass
class EvaluationCase:
    name: str
    assessment: CreditAssessment
    expected_grade: RatingGrade | None = None
    expected_decision: LendingDecision | None = None
    min_research_sufficiency: float = 0.0
    min_citation_coverage: float = 0.0
    expect_contradictions: int | None = None


@dataclass
class CaseResult:
    name: str
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


@dataclass
class SuiteResult:
    cases: list[CaseResult]
    passed: bool
    score: float


def evaluate_case(case: EvaluationCase) -> CaseResult:
    """Evaluate one assessment against its expected deterministic and research outcomes."""
    assessment = case.assessment
    failures: list[str] = []
    metrics: dict[str, Any] = {}

    grade = assessment.scorecard.grade
    decision = assessment.scorecard.decision
    metrics["grade"] = grade.value
    metrics["decision"] = decision.value
    if case.expected_grade and grade != case.expected_grade:
        failures.append(f"grade {grade.value} != expected {case.expected_grade.value}")
    if case.expected_decision and decision != case.expected_decision:
        failures.append(
            f"decision {decision.value} != expected {case.expected_decision.value}"
        )

    research = assessment.research
    if research is None:
        if (
            case.min_research_sufficiency > 0
            or case.min_citation_coverage > 0
            or case.expect_contradictions is not None
        ):
            failures.append("research report missing")
    else:
        metrics.update(_research_metrics(research))
        if research.sufficiency_score < case.min_research_sufficiency:
            failures.append(
                f"research sufficiency {research.sufficiency_score:.2f} < "
                f"{case.min_research_sufficiency:.2f}"
            )
        if metrics["citation_coverage"] < case.min_citation_coverage:
            failures.append(
                f"citation coverage {metrics['citation_coverage']:.2f} < "
                f"{case.min_citation_coverage:.2f}"
            )
        if (
            case.expect_contradictions is not None
            and len(research.contradictions) != case.expect_contradictions
        ):
            failures.append(
                f"contradictions {len(research.contradictions)} != "
                f"expected {case.expect_contradictions}"
            )
        if research.degraded:
            failures.append("research degraded")

    critique = assessment.critique
    metrics["critic_passed"] = critique.passed if critique else None
    if critique is None:
        failures.append("critic result missing")
    elif not critique.passed:
        failures.append(
            "critic failed: " + "; ".join(issue.rule for issue in critique.issues)
        )

    policy = assessment.policy
    metrics["policy_present"] = policy is not None
    metrics["requires_human"] = policy.requires_human if policy else None
    if policy is None:
        failures.append("policy decision missing")
    elif assessment.scorecard.hard_stop_reason and not policy.requires_human:
        failures.append("hard stop did not force human review")

    return CaseResult(
        name=case.name,
        passed=not failures,
        metrics=metrics,
        failures=failures,
    )


def evaluate_suite(cases: list[EvaluationCase]) -> SuiteResult:
    """Evaluate a list of cases and return a pass/fail suite with a simple score."""
    results = [evaluate_case(case) for case in cases]
    passed = bool(results) and all(result.passed for result in results)
    score = round(
        sum(1.0 if result.passed else 0.0 for result in results) / max(1, len(results)),
        4,
    )
    return SuiteResult(cases=results, passed=passed, score=score)


def load_cases(path: str | Path) -> list[EvaluationCase]:
    """Load JSON cases: ``{"name": ..., "assessment": <CreditAssessment dump>}``."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("evaluation file must contain a JSON list")
    cases = []
    for row in rows:
        cases.append(
            EvaluationCase(
                name=str(row["name"]),
                assessment=CreditAssessment.model_validate(row["assessment"]),
                expected_grade=RatingGrade(row["expected_grade"])
                if row.get("expected_grade")
                else None,
                expected_decision=LendingDecision(row["expected_decision"])
                if row.get("expected_decision")
                else None,
                min_research_sufficiency=float(
                    row.get("min_research_sufficiency") or 0
                ),
                min_citation_coverage=float(row.get("min_citation_coverage") or 0),
                expect_contradictions=row.get("expect_contradictions"),
            )
        )
    return cases


def _research_metrics(research) -> dict[str, Any]:
    questions = research.plan.questions
    mandatory = [question for question in questions if question.mandatory]
    answered = [
        question
        for question in mandatory
        if question.status
        in (ResearchQuestionStatus.ANSWERED, ResearchQuestionStatus.PARTIAL)
    ]
    findings = research.findings
    cited = [finding for finding in findings if finding.citations]
    grades = [item.grade.credibility for item in research.evidence]
    source_quality = {
        "high": 1.0,
        "medium": 0.7,
        "low": 0.35,
    }
    return {
        "mandatory_coverage": round(len(answered) / max(1, len(mandatory)), 4),
        "citation_coverage": round(len(cited) / max(1, len(findings)), 4),
        "source_quality": round(
            sum(source_quality.get(grade, 0.0) for grade in grades)
            / max(1, len(grades)),
            4,
        ),
        "findings": len(findings),
        "adverse_findings": sum(
            1 for finding in findings if finding.stance == EvidenceStance.RISK
        ),
        "contradictions": len(research.contradictions),
        "sufficiency": research.sufficiency_score,
        "queries": research.queries_run,
        "pages": research.pages_read,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: evaluate a JSON case file and print a compact report."""
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("usage: python -m credit_risk.evaluation <cases.json>")
        return 2
    result = evaluate_suite(load_cases(args[0]))
    for case in result.cases:
        status = "PASS" if case.passed else "FAIL"
        print(f"[{status}] {case.name}")
        for key, value in case.metrics.items():
            print(f"    {key}: {value}")
        for failure in case.failures:
            print(f"    ! {failure}")
    print(f"\nsuite: {'PASS' if result.passed else 'FAIL'} score={result.score:.0%}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
