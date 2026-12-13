"""Tests for the question-driven research agent and its deterministic guards."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from credit_risk.actions import propose_actions
from credit_risk.critic import critique_assessment
from credit_risk.memory import _summarise
from credit_risk.policy import evaluate_policy
from credit_risk.research.adapter import to_web_sentiment
from credit_risk.research.agent import ResearchAgent, ResearchBudget
from credit_risk.research.contradictions import detect_contradictions
from credit_risk.research.grading import canonical_url, grade_source
from credit_risk.research.questions import build_research_plan, load_question_bank
from credit_risk.research.red_flags import RedFlag
from credit_risk.research.sufficiency import evaluate_sufficiency
from credit_risk.schemas import (
    CompanySeed,
    CreditAssessment,
    CreditMemo,
    CreditScorecard,
    EvidenceStance,
    FacilityRequest,
    LendingDecision,
    PriorCase,
    RatingGrade,
    ResearchFinding,
    ResearchPlan,
    ResearchQuestion,
    ResearchQuestionStatus,
    SectorBenchmarkResult,
    SourceGrade,
    WebEvidenceItem,
)


class FakeLLM:
    """Small scripted chat model for the research agent's three JSON calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def invoke(self, messages):
        system = messages[0].content
        user = messages[1].content
        self.calls.append(system)
        if "credit-research planner" in system:
            return _message(
                json.dumps(
                    [
                        {
                            "id": "covenant_waiver",
                            "text": "Has the company disclosed a covenant waiver?",
                            "dimension": "credit_distress",
                            "rationale": "Leverage is high.",
                            "weight": 2,
                            "queries": ["Acme covenant waiver"],
                        }
                    ]
                )
            )
        if "improve search queries" in system:
            return _message("{}")
        url = _first_url(user)
        return _message(
            json.dumps(
                {
                    "status": "answered",
                    "answer": "Public evidence shows a regulatory investigation.",
                    "confidence": "high",
                    "citations": [url],
                    "findings": [
                        {
                            "topic": "regulatory investigation",
                            "category": "regulatory",
                            "claim": "A regulator opened an investigation into the company.",
                            "stance": "risk",
                            "severity": "high",
                            "confidence": "high",
                            "citations": [url],
                        }
                    ],
                    "contradictions": [],
                    "gaps": [],
                }
            )
        )


def _message(content: str):
    return type("Message", (), {"content": content})()


def _first_url(prompt: str) -> str:
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("url: "):
            return stripped.removeprefix("url: ").strip()
    return "https://example.com/fallback"


def test_question_bank_loads_and_mandatory_questions_are_versioned():
    bank = load_question_bank()
    assert bank["bank_version"]
    plan = build_research_plan(
        CompanySeed(company_name="Acme Ltd", country="UK", industry="Manufacturing"),
        llm=None,
        red_flags=[RedFlag("high_leverage", "Debt/EBITDA is 6x.", "high")],
    )
    mandatory = [question for question in plan.questions if question.mandatory]
    dynamic = [question for question in plan.questions if not question.mandatory]
    assert len(mandatory) == 9
    assert dynamic
    assert plan.bank_version == bank["bank_version"]
    assert all("{" not in query for question in mandatory for query in question.queries)


def test_source_grading_prefers_primary_and_major_press():
    seed = CompanySeed(company_name="Acme Ltd")
    now = datetime.now(timezone.utc)
    gov = grade_source(
        seed,
        title="Acme Ltd enforcement action",
        url="https://www.sec.gov/litigation/acme",
        snippet="The SEC announced an enforcement action against Acme Ltd.",
        published=(now - timedelta(days=10)).isoformat(),
        excerpt="Acme Ltd enforcement action. " * 20,
        now=now,
    )
    press = grade_source(
        seed,
        title="Acme Ltd faces investigation",
        url="https://www.reuters.com/business/acme-investigation",
        snippet="Reuters reports an investigation into Acme Ltd.",
        published=(now - timedelta(days=20)).isoformat(),
        excerpt="Acme Ltd investigation. " * 20,
        now=now,
    )
    blog = grade_source(
        seed,
        title="Acme Ltd",
        url="https://random-blog.example/post/1",
        snippet="Some commentary.",
        published=None,
        now=now,
    )
    assert gov.tier == 1 and gov.is_primary
    assert press.tier == 2 and press.credibility == "high"
    assert blog.tier == 4 and blog.credibility == "low"
    assert (
        canonical_url("https://Example.com/a/?utm_source=x#frag")
        == "https://example.com/a"
    )


def test_contradictions_require_both_sides_and_can_be_resolved_by_source_tier():
    risk_url = "https://www.sec.gov/acme-risk"
    positive_url = "https://random-blog.example/acme-positive"
    evidence = {
        risk_url: _evidence(risk_url, tier=1, credibility="high"),
        positive_url: _evidence(positive_url, tier=4, credibility="low"),
    }
    findings = [
        _finding(risk_url, EvidenceStance.RISK, "fraud"),
        _finding(positive_url, EvidenceStance.POSITIVE, "fraud"),
    ]
    contradictions = detect_contradictions(findings, evidence)
    assert len(contradictions) == 1
    assert contradictions[0].resolved is True
    assert "stronger source" in contradictions[0].resolution


def test_sufficiency_gate_reports_missing_mandatory_questions():
    plan = ResearchPlan(
        bank_version="1",
        company_name="Acme Ltd",
        questions=[
            ResearchQuestion(
                id="identity",
                text="Who is the borrower?",
                mandatory=True,
                status=ResearchQuestionStatus.ANSWERED,
                confidence="high",
            ),
            ResearchQuestion(
                id="adverse",
                text="Any adverse legal event?",
                mandatory=True,
                status=ResearchQuestionStatus.UNANSWERED,
            ),
        ],
    )
    result = evaluate_sufficiency(plan, [], [], {})
    assert result.sufficient is False
    assert result.mandatory_coverage < 0.8
    assert any("adverse" in gap for gap in result.gaps)


def test_research_agent_answers_mandatory_and_dynamic_questions():
    seed = CompanySeed(company_name="Acme Ltd", country="UK", industry="Manufacturing")

    def search(query: str, max_results: int = 5):
        return [
            {
                "title": f"Acme Ltd news: {query}",
                "url": f"https://example.com/{abs(hash(query))}",
                "snippet": "Acme Ltd is under regulatory investigation.",
                "source": "web",
                "published": "2026-01-01",
            }
        ]

    def read_page(url: str) -> str:
        return "Acme Ltd regulatory investigation and fraud probe. " * 30

    agent = ResearchAgent(
        seed,
        llm=FakeLLM(),
        web_search_fn=search,
        news_search_fn=search,
        read_page_fn=read_page,
        red_flags=[RedFlag("high_leverage", "Debt/EBITDA is 6x.", "high")],
        budget=ResearchBudget(
            max_iterations=1,
            max_results_per_query=2,
            queries_per_question=1,
            max_pages_per_question=1,
        ),
    )
    report = agent.run()
    assert report.plan.questions
    assert len([q for q in report.plan.questions if q.mandatory]) == 9
    assert any(not q.mandatory for q in report.plan.questions)
    assert report.findings
    assert report.evidence
    assert report.sufficient is True
    assert report.queries_run > 0
    assert report.pages_read > 0
    sentiment = to_web_sentiment(report)
    assert sentiment.adverse_findings
    assert sentiment.citations


def test_policy_allows_a_clean_case_to_proceed_without_escalation():
    assessment = CreditAssessment(
        facility=FacilityRequest(amount=10_000_000),
        scorecard=CreditScorecard(decision=LendingDecision.APPROVE),
        benchmark=SectorBenchmarkResult(),
    )
    policy = evaluate_policy(assessment)
    assert policy.requires_human is False
    assert policy.allowed_actions


def test_policy_escalates_low_research_sufficiency():
    assessment = CreditAssessment(
        facility=FacilityRequest(amount=10_000_000),
        scorecard=CreditScorecard(decision=LendingDecision.APPROVE),
        research=_report_stub(sufficiency=0.2),
    )
    policy = evaluate_policy(assessment, research_requested=True)
    assert policy.requires_human is True
    assert any("sufficiency" in reason.lower() for reason in policy.reasons)


def test_policy_escalates_high_severity_research_findings():
    report = _report_stub(sufficiency=0.9)
    report.findings.append(
        ResearchFinding(
            question_id="adverse",
            topic="regulatory investigation",
            category="regulatory",
            claim="A regulator opened an investigation.",
            stance=EvidenceStance.RISK,
            severity="high",
            citations=["https://www.reuters.com/acme-probe"],
        )
    )
    assessment = CreditAssessment(
        facility=FacilityRequest(amount=10_000_000),
        scorecard=CreditScorecard(decision=LendingDecision.APPROVE),
        research=report,
    )
    policy = evaluate_policy(assessment, research_requested=True)
    assert policy.requires_human is True
    assert any("regulatory" in reason.lower() for reason in policy.reasons)


def test_policy_escalates_refer_to_committee():
    assessment = CreditAssessment(
        facility=FacilityRequest(amount=10_000_000),
        scorecard=CreditScorecard(decision=LendingDecision.REFER_CREDIT_COMMITTEE),
    )
    policy = evaluate_policy(assessment)
    assert policy.requires_human is True
    assert any("committee" in reason.lower() for reason in policy.reasons)


def test_critic_catches_unsupported_number_and_passes_grounded_memo():
    assessment = CreditAssessment(
        scorecard=CreditScorecard(
            grade=RatingGrade.BBB, decision=LendingDecision.APPROVE
        ),
        memo=CreditMemo(
            executive_summary="Grade BBB. Decision approve.",
            financial_analysis="Revenue was 999,999 which is unsupported.",
        ),
    )
    critique = critique_assessment(assessment)
    assert critique.passed is False
    assert any(issue.rule == "memo.unsupported_number" for issue in critique.issues)

    clean = CreditAssessment(
        scorecard=CreditScorecard(
            grade=RatingGrade.BBB, decision=LendingDecision.APPROVE
        ),
        memo=CreditMemo(
            executive_summary="Grade BBB. Decision approve.",
            financial_analysis="The deterministic score is neutral.",
        ),
    )
    clean_critique = critique_assessment(clean)
    assert clean_critique.passed is True


def test_critic_does_not_mistake_article_for_grade_a():
    assessment = CreditAssessment(
        scorecard=CreditScorecard(
            grade=RatingGrade.A, decision=LendingDecision.APPROVE
        ),
        memo=CreditMemo(
            executive_summary="The company is a borrower with adequate liquidity.",
            financial_analysis="Leverage is moderate.",
        ),
    )
    critique = critique_assessment(assessment)
    assert any(issue.rule == "memo.grade_not_stated" for issue in critique.issues)


def test_critic_accepts_raw_or_spaced_decision_phrase():
    assessment = CreditAssessment(
        scorecard=CreditScorecard(
            grade=RatingGrade.BBB, decision=LendingDecision.REFER_CREDIT_COMMITTEE
        ),
        memo=CreditMemo(
            executive_summary="Grade BBB. Decision refer_credit_committee.",
            financial_analysis="Leverage is moderate.",
        ),
    )
    critique = critique_assessment(assessment)
    assert all(issue.rule != "memo.decision_not_stated" for issue in critique.issues)


def test_actions_and_memory_are_explicit_records():
    assessment = CreditAssessment(
        facility=FacilityRequest(amount=100),
        scorecard=CreditScorecard(decision=LendingDecision.REFER_CREDIT_COMMITTEE),
    )
    actions = propose_actions(assessment)
    assert any(action.action == "human_review" for action in actions)
    assert any(action.action == "refer_to_committee" for action in actions)
    summary = _summarise(
        [
            PriorCase(
                version_id="v1",
                grade="BB",
                decision="refer_credit_committee",
                key_risks=["leverage"],
                research_gaps=["adverse"],
            )
        ]
    )
    assert "grade=BB" in summary


def _evidence(url: str, *, tier: int, credibility: str) -> WebEvidenceItem:
    return WebEvidenceItem(
        dimension="adverse",
        query="q",
        url=url,
        grade=SourceGrade(tier=tier, credibility=credibility, match_score=0.9),
    )


def _finding(url: str, stance: EvidenceStance, topic: str) -> ResearchFinding:
    return ResearchFinding(
        question_id="q1",
        topic=topic,
        category=topic,
        claim=f"{topic} claim",
        stance=stance,
        severity="high",
        citations=[url],
    )


def _report_stub(*, sufficiency: float):
    from credit_risk.schemas import ResearchReport

    return ResearchReport(
        seed=CompanySeed(company_name="Acme Ltd"),
        plan=ResearchPlan(bank_version="1", company_name="Acme Ltd"),
        sufficiency_score=sufficiency,
    )
