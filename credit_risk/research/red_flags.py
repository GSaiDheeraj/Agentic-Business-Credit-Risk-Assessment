"""Deterministic red-flag derivation used to plan case-specific research questions.

The model should not have to rediscover from scratch why a case is unusual. Python
already knows which audit opinion was extracted, whether equity is negative, or whether
the facility looks like a refinancing. These facts become the input to the research
planner, so the questions it asks are grounded in the case rather than generic.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ratios import group_by_period, order_periods
from ..schemas import (
    AuditOpinion,
    CaseMemory,
    CompanyMetadata,
    FacilityRequest,
    LineItem,
    NoteItem,
    StandardLabel,
)


@dataclass(frozen=True)
class RedFlag:
    code: str
    description: str
    severity: str = "medium"  # low|medium|high
    source: str = "financials"


_NEGATIVE_AUDIT_OPINIONS = {
    AuditOpinion.QUALIFIED,
    AuditOpinion.ADVERSE,
    AuditOpinion.DISCLAIMER,
}

_RISK_COMMENTARY_TERMS = (
    "covenant",
    "default",
    "going concern",
    "downturn",
    "impairment",
    "restructur",
    "liquidity",
    "decline",
    "loss",
)


def derive_red_flags(
    company: CompanyMetadata,
    line_items: list[LineItem],
    notes: list[NoteItem],
    facility: FacilityRequest,
    memory: CaseMemory | None = None,
) -> list[RedFlag]:
    """Return explainable red flags from extracted facts, newest period first."""
    flags: list[RedFlag] = []
    grouped = group_by_period(line_items)
    periods = order_periods(list(grouped))
    latest = grouped.get(periods[-1], {}) if periods else {}
    prior = grouped.get(periods[-2], {}) if len(periods) >= 2 else {}

    flags.extend(_balance_sheet_flags(latest))
    flags.extend(_performance_flags(latest, prior))
    flags.extend(_audit_flags(company, notes))
    flags.extend(_facility_flags(company, facility, latest))
    flags.extend(_memory_flags(memory))
    return flags


def _value(values: dict, label: StandardLabel) -> float | None:
    got = values.get(label)
    return got[0] if got else None


def _balance_sheet_flags(latest: dict) -> list[RedFlag]:
    flags: list[RedFlag] = []
    equity = _value(latest, StandardLabel.TOTAL_EQUITY)
    if equity is not None and equity < 0:
        flags.append(
            RedFlag(
                "negative_equity",
                f"Reported equity is negative ({equity:,.0f}).",
                "high",
            )
        )

    current_assets = _value(latest, StandardLabel.CURRENT_ASSETS)
    current_liabilities = _value(latest, StandardLabel.CURRENT_LIABILITIES)
    if current_assets is not None and current_liabilities and current_liabilities > 0:
        current_ratio = current_assets / current_liabilities
        if current_ratio < 1.0:
            flags.append(
                RedFlag(
                    "liquidity_pressure",
                    f"Current ratio is {current_ratio:.2f} (< 1.0).",
                    "high" if current_ratio < 0.8 else "medium",
                )
            )

    debt = _value(latest, StandardLabel.TOTAL_DEBT)
    ebitda = _value(latest, StandardLabel.EBITDA)
    if debt is not None and ebitda and ebitda > 0:
        leverage = debt / ebitda
        if leverage >= 4.0:
            flags.append(
                RedFlag(
                    "high_leverage",
                    f"Total debt / EBITDA is {leverage:.1f}x.",
                    "high" if leverage >= 6.0 else "medium",
                )
            )
    return flags


def _performance_flags(latest: dict, prior: dict) -> list[RedFlag]:
    flags: list[RedFlag] = []
    net_income = _value(latest, StandardLabel.NET_INCOME)
    if net_income is not None and net_income < 0:
        flags.append(
            RedFlag(
                "net_loss",
                f"Latest reported net income is negative ({net_income:,.0f}).",
                "high",
            )
        )

    operating_cash_flow = _value(latest, StandardLabel.OPERATING_CASH_FLOW)
    if operating_cash_flow is not None and operating_cash_flow < 0:
        flags.append(
            RedFlag(
                "negative_operating_cash_flow",
                f"Latest operating cash flow is negative ({operating_cash_flow:,.0f}).",
                "high",
            )
        )

    revenue = _value(latest, StandardLabel.REVENUE)
    prior_revenue = _value(prior, StandardLabel.REVENUE)
    if revenue is not None and prior_revenue and prior_revenue > 0:
        change = (revenue - prior_revenue) / prior_revenue
        if change <= -0.10:
            flags.append(
                RedFlag(
                    "revenue_decline",
                    f"Revenue fell {abs(change):.0%} versus the prior period.",
                    "high" if change <= -0.20 else "medium",
                )
            )
    return flags


def _audit_flags(company: CompanyMetadata, notes: list[NoteItem]) -> list[RedFlag]:
    flags: list[RedFlag] = []
    if company.audit_opinion in _NEGATIVE_AUDIT_OPINIONS:
        flags.append(
            RedFlag(
                "audit_opinion",
                f"Audit opinion is {company.audit_opinion.value}.",
                "high",
                "audit",
            )
        )
    if any(note.category == "going_concern" for note in notes):
        flags.append(
            RedFlag(
                "going_concern",
                "A going-concern uncertainty is disclosed in the notes.",
                "high",
                "notes",
            )
        )
    if any(note.category == "litigation" for note in notes):
        flags.append(
            RedFlag(
                "disclosed_litigation",
                "Litigation or legal proceedings are disclosed in the notes.",
                "high",
                "notes",
            )
        )
    if any(note.category in ("guarantee", "operating_lease") for note in notes):
        flags.append(
            RedFlag(
                "contingent_obligations",
                "Material guarantees or lease commitments are disclosed.",
                "medium",
                "notes",
            )
        )
    commentary = (company.management_commentary or "").lower()
    if any(term in commentary for term in _RISK_COMMENTARY_TERMS):
        flags.append(
            RedFlag(
                "risk_commentary",
                "Management commentary contains risk or deterioration language.",
                "medium",
                "commentary",
            )
        )
    return flags


def _facility_flags(
    company: CompanyMetadata,
    facility: FacilityRequest,
    latest: dict,
) -> list[RedFlag]:
    purpose = (facility.purpose or "").lower()
    if "refinanc" in purpose or "repay" in purpose:
        return [
            RedFlag(
                "refinancing_need",
                "The facility is described as refinancing or repayment of existing debt.",
                "medium",
                "facility",
            )
        ]
    revenue = _value(latest, StandardLabel.REVENUE)
    if facility.amount and revenue and revenue > 0 and facility.amount / revenue > 0.25:
        return [
            RedFlag(
                "large_facility",
                f"Requested facility is {facility.amount / revenue:.0%} of latest revenue.",
                "medium",
                "facility",
            )
        ]
    return []


def _memory_flags(memory: CaseMemory | None) -> list[RedFlag]:
    if memory is None or not memory.prior_cases:
        return []
    latest = memory.prior_cases[0]
    return [
        RedFlag(
            "prior_assessment",
            f"Prior assessment {latest.version_id} was {latest.grade or 'ungraded'} / "
            f"{latest.decision or 'undecided'} with gaps: "
            f"{', '.join(latest.research_gaps[:3]) or 'none recorded'}.",
            "medium",
            "memory",
        )
    ]
