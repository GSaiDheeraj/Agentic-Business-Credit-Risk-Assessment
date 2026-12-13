"""Integration test for the real supervisor with deterministic stages mocked at the edge."""

from __future__ import annotations

from credit_risk.agent_graph import run_credit_assessment
from credit_risk.orchestration import nodes as supervisor_nodes
from credit_risk.pipeline import EnrichedPack
from credit_risk.schemas import (
    AuditOpinion,
    CompanyMetadata,
    CreditMemo,
    DataReconciliation,
    FacilityRequest,
    LineItem,
    PeriodType,
    StandardLabel,
)


def test_assessment_workflow_produces_policy_critique_and_trace(
    db_session, monkeypatch
):
    enriched = _enriched_pack()

    monkeypatch.setattr(
        supervisor_nodes, "enrich_with_market_data", lambda pack, ticker: enriched
    )

    def fake_memo(assessment, critique=None):
        scorecard = assessment.scorecard
        return CreditMemo(
            executive_summary=(
                f"Grade {scorecard.grade.value}. Decision {scorecard.decision.value}. "
                "The deterministic scorecard drives the recommendation."
            ),
            financial_analysis="Leverage and liquidity are assessed from the filed accounts.",
            key_risks=["Leverage remains the main sensitivity."],
        )

    monkeypatch.setattr(supervisor_nodes, "synthesize_credit_memo", fake_memo)

    result = run_credit_assessment(
        [],
        company_name="Acme Ltd",
        enable_web_sentiment=False,
        session=db_session,
    )
    assessment = result["assessment"]
    assert assessment.policy is not None
    assert assessment.critique is not None and assessment.critique.passed
    assert assessment.agent_trace
    assert [step.node for step in assessment.agent_trace][0] == "plan"
    assert len({(step.node, step.detail) for step in assessment.agent_trace}) == len(
        assessment.agent_trace
    )
    assert assessment.memory is not None
    assert assessment.research is None
    assert result["version_id"]
    assert result["metrics"]["grade"] == assessment.scorecard.grade.value


def _enriched_pack() -> EnrichedPack:
    company = CompanyMetadata(
        company_name="Acme Ltd",
        industry="Manufacturing",
        country="UK",
        audit_opinion=AuditOpinion.CLEAN,
    )
    items: list[LineItem] = []
    for period in ("FY2024", "FY2025"):
        scale = 1.0 if period == "FY2025" else 0.9
        for label, value in (
            (StandardLabel.REVENUE, 100_000_000),
            (StandardLabel.EBITDA, 20_000_000),
            (StandardLabel.INTEREST_EXPENSE, 2_000_000),
            (StandardLabel.NET_INCOME, 8_000_000),
            (StandardLabel.TOTAL_DEBT, 30_000_000),
            (StandardLabel.TOTAL_EQUITY, 50_000_000),
            (StandardLabel.CURRENT_ASSETS, 40_000_000),
            (StandardLabel.CURRENT_LIABILITIES, 20_000_000),
            (StandardLabel.OPERATING_CASH_FLOW, 12_000_000),
        ):
            items.append(
                LineItem(
                    label=label.value,
                    standardised_label=label,
                    value=value * scale,
                    period=period,
                    period_type=PeriodType.ANNUAL,
                )
            )
    return EnrichedPack(
        company=company,
        line_items=items,
        notes=[],
        facility=FacilityRequest(amount=15_000_000, purpose="working capital"),
        reconciliation=DataReconciliation(),
        yfinance_items=[],
        documents_indexed=0,
    )
