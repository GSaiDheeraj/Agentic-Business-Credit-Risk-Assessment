"""State and runtime context for the credit-assessment supervisor."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypedDict

from sqlalchemy.orm import Session

from ..pipeline import EnrichedPack, ExtractedPack
from ..research.agent import ResearchBudget
from ..schemas import (
    AgentStep,
    CaseMemory,
    CreditAssessment,
    ResearchReport as ResearchReportSchema,
    WebSentimentResult,
)

ResearchRunner = Callable[..., ResearchReportSchema]


class AssessmentState(TypedDict, total=False):
    """Serializable working state passed between supervisor nodes."""

    pdf_paths: list[str]
    company_name: str
    ticker: str
    search_region: str | None
    enable_web_sentiment: bool
    pack: ExtractedPack
    enriched: EnrichedPack
    assessment: CreditAssessment
    research: ResearchReportSchema | None
    research_requested: bool
    research_error: str | None
    web_sentiment: WebSentimentResult | None
    memory: CaseMemory | None
    route: str


@dataclass
class RunContext:
    """Non-serializable dependencies and audit state for one workflow execution."""

    session: Session
    version_id: str
    llm: Any | None = None
    require_human_approval: bool = False
    research_budget: ResearchBudget | None = None
    research_runner: ResearchRunner | None = None
    trace: list[AgentStep] = field(default_factory=list)
