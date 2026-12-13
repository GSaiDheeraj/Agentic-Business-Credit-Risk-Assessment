"""Tests for the offline evaluation harness."""

from __future__ import annotations

import json

from credit_risk.evaluation import (
    EvaluationCase,
    evaluate_case,
    evaluate_suite,
    load_cases,
)
from credit_risk.schemas import (
    CompanySeed,
    CreditAssessment,
    CreditScorecard,
    Critique,
    EvidenceStance,
    PolicyDecision,
    RatingGrade,
    ResearchFinding,
    ResearchPlan,
    ResearchQuestion,
    ResearchQuestionStatus,
    ResearchReport,
    SourceGrade,
    WebEvidenceItem,
)


def test_evaluation_passes_a_grounded_case():
    assessment = _assessment()
    result = evaluate_suite(
        [
            EvaluationCase(
                name="grounded",
                assessment=assessment,
                expected_grade=RatingGrade.BBB,
                min_research_sufficiency=0.80,
                min_citation_coverage=1.0,
                expect_contradictions=0,
            )
        ]
    )
    assert result.passed is True
    assert result.cases[0].metrics["citation_coverage"] == 1.0
    assert result.cases[0].metrics["critic_passed"] is True


def test_evaluation_fails_on_grade_mismatch_and_bad_policy():
    assessment = _assessment()
    assessment.policy = PolicyDecision(policy_version="2026.1", requires_human=False)
    case = EvaluationCase(
        name="wrong-grade",
        assessment=assessment,
        expected_grade=RatingGrade.A,
        min_research_sufficiency=0.95,
    )
    result = evaluate_case(case)
    assert result.passed is False
    assert any("grade" in failure for failure in result.failures)
    assert any("sufficiency" in failure for failure in result.failures)


def test_evaluation_fails_when_required_research_is_missing():
    assessment = _assessment()
    assessment.research = None
    result = evaluate_case(
        EvaluationCase(
            name="no-research", assessment=assessment, min_research_sufficiency=0.7
        )
    )
    assert result.passed is False
    assert "research report missing" in result.failures


def test_load_cases_round_trips_a_dump(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": "loaded",
                    "assessment": _assessment().model_dump(mode="json"),
                    "expected_grade": "BBB",
                    "expected_decision": "approve",
                    "min_research_sufficiency": 0.5,
                }
            ]
        ),
        encoding="utf-8",
    )
    cases = load_cases(path)
    assert cases[0].name == "loaded"
    assert cases[0].expected_grade == RatingGrade.BBB


def _assessment() -> CreditAssessment:
    url = "https://www.reuters.com/acme-investigation"
    report = ResearchReport(
        seed=CompanySeed(company_name="Acme Ltd"),
        plan=ResearchPlan(
            bank_version="1",
            company_name="Acme Ltd",
            questions=[
                ResearchQuestion(
                    id="identity",
                    text="Who is the borrower?",
                    mandatory=True,
                    status=ResearchQuestionStatus.ANSWERED,
                )
            ],
        ),
        findings=[
            ResearchFinding(
                question_id="identity",
                topic="identity",
                category="identity",
                claim="Acme Ltd is the borrower.",
                stance=EvidenceStance.NEUTRAL,
                severity="low",
                citations=[url],
            )
        ],
        evidence=[
            WebEvidenceItem(
                dimension="general_news",
                query="Acme Ltd",
                url=url,
                grade=SourceGrade(tier=2, credibility="high", match_score=0.9),
            )
        ],
        sufficiency_score=0.9,
    )
    return CreditAssessment(
        scorecard=CreditScorecard(grade=RatingGrade.BBB),
        research=report,
        critique=Critique(passed=True, score=1.0),
        policy=PolicyDecision(policy_version="2026.1", requires_human=False),
    )
