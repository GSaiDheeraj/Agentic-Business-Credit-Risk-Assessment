"""Compatibility wrapper for the old web-sentiment entry point.

The fixed six-dimension collector and one-shot sentiment prompt were replaced by the
question-driven research agent in ``credit_risk.research``. This wrapper exists only so
older callers that imported ``run_web_sentiment`` keep working; new code should use
``ResearchAgent`` directly so it can supply the extracted financial context and memory.
"""

from __future__ import annotations

from typing import Any

from ..research.adapter import to_web_sentiment
from ..research.agent import run_research
from ..schemas import (
    CaseMemory,
    CompanyMetadata,
    CompanySeed,
    FacilityRequest,
    LineItem,
    NoteItem,
    WebSentimentResult,
)


def run_web_sentiment(
    seed: CompanySeed,
    *,
    llm: Any | None = None,
    company: CompanyMetadata | None = None,
    line_items: list[LineItem] | None = None,
    notes: list[NoteItem] | None = None,
    facility: FacilityRequest | None = None,
    memory: CaseMemory | None = None,
) -> WebSentimentResult:
    """Run the research agent and adapt its report to the legacy sentiment contract."""
    report = run_research(
        seed,
        llm=llm,
        company=company,
        line_items=line_items,
        notes=notes,
        facility=facility,
        memory=memory,
    )
    return to_web_sentiment(report)
