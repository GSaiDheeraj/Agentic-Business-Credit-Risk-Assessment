"""
Orchestration for SME-through-large-corporate credit risk assessment.

The submission pack is indexed once, then grounded extraction reads the company
metadata, every financial line item (multi-period), the notes and the facility request.
The supervisor then decides whether to run the question-driven research agent, scores the
case deterministically, writes the memo through a critic loop, and applies the policy
boundary.

    submission PDFs
      -> doc_index (pages + embeddings)
      -> extract_company_metadata / line_items / notes / facility          (LLM, grounded)
      -> yfinance fallback                                                 (free market data)
      -> research agent                                                    (LLM + free web)
           mandatory + case-specific questions
           -> web/news search -> page reads -> source grading
           -> grounded findings -> contradictions -> sufficiency loop
      -> compute_ratios / benchmark_ratios / analyse_trends / score_case   (deterministic)
      -> synthesize_credit_memo                                           (LLM, grounded)
      -> critic                                                            (deterministic + rewrite)
      -> policy boundary                                                   (deterministic)
      -> human review

Only language work is done by the model. Every decision-bearing number, grade, decision,
hard stop, source grade, and autonomy boundary is computed in deterministic Python.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.orm import Session

from .config import EMBED_MODEL_NAME, LLM_MODEL_NAME, get_llm
from .db.models import AssessmentVersion
from .db.session import get_session
from .logconf import get_logger
from .orchestration import RunContext, run_workflow
from .schemas import CreditAssessment
from .status_tracker import set_phase

_log = get_logger()


def assess_pack(
    session: Session,
    version: AssessmentVersion,
    pdf_paths: list[str],
    company_name: str = "",
    ticker: str = "",
    search_region: str | None = None,
    enable_web_sentiment: bool = True,
    require_human_approval: bool = False,
) -> CreditAssessment:
    """Run the full supervised credit workflow and return the result.

    Documents are the primary source. If a `ticker` is supplied, any financial line item
    or period the documents do not cover is filled from Yahoo Finance (`yfinance`) — the
    documents always win on cells they do contain. The pack may even be empty (no PDFs):
    then the assessment runs on yfinance fundamentals alone.

    If a company name is available and `enable_web_sentiment` is True, the research agent
    asks mandatory policy questions plus case-specific questions derived from the
    extracted red flags, searches web/news, reads pages, grades sources, detects
    contradictions, and loops until its deterministic sufficiency gate passes or its
    budget is exhausted. Both market data and research fail soft; scoring proceeds on
    whatever is available and the policy layer sees that enrichment was degraded.

    `require_human_approval=True` compiles the graph with a checkpointed interrupt before
    finalization. The default API path leaves it False and uses the existing post-run
    review endpoint; the flag exists for synchronous/CLI runs that want a true pause.
    """
    _log.info("=" * 70)
    _log.info(
        "ASSESS start: documents=%d, ticker=%s, company_name=%r",
        len(pdf_paths),
        ticker.strip() or "—",
        company_name or "—",
    )
    context = RunContext(
        session=session,
        version_id=version.id,
        require_human_approval=require_human_approval,
    )
    return run_workflow(
        context,
        pdf_paths=pdf_paths,
        company_name=company_name,
        ticker=ticker,
        search_region=search_region,
        enable_web_sentiment=enable_web_sentiment,
    )


def answer_question(assessment: CreditAssessment, question: str) -> str:
    """Answer a follow-up question from the completed, authoritative assessment."""
    scorecard = assessment.scorecard
    latest = assessment.ratios_by_period[-1] if assessment.ratios_by_period else None
    compact = {
        "company": assessment.company.company_name,
        "grade": scorecard.grade.value,
        "band": scorecard.band.value,
        "normalized_score": scorecard.normalized_score,
        "decision": scorecard.decision.value,
        "pd": scorecard.probability_of_default,
        "lgd": scorecard.loss_given_default,
        "latest_ratios": (
            {name: ratio.value for name, ratio in latest.ratios.items() if ratio.value is not None}
            if latest
            else {}
        ),
        "active_factors": [
            {"factor": factor.factor.value, "severity": factor.severity, "evidence": factor.evidence}
            for factor in scorecard.factors
            if factor.present
        ],
        "sector_position": assessment.benchmark.overall_position,
        "material_gaps": assessment.benchmark.material_gaps,
        "trajectory": assessment.trend.overall_trajectory,
        "web_sentiment": (
            {
                "overall": assessment.web_sentiment.overall_sentiment,
                "disambiguation_confidence": assessment.web_sentiment.disambiguation_confidence,
                "adverse_findings": [
                    {
                        "category": finding.category,
                        "summary": finding.summary,
                        "severity": finding.severity,
                        "source_grade": finding.source_grade,
                    }
                    for finding in assessment.web_sentiment.adverse_findings
                ],
            }
            if assessment.web_sentiment
            else None
        ),
        "research": (
            {
                "summary": assessment.research.summary,
                "sufficiency_score": assessment.research.sufficiency_score,
                "gaps": assessment.research.gaps,
                "contradictions": [
                    {"topic": row.topic, "resolved": row.resolved, "resolution": row.resolution}
                    for row in assessment.research.contradictions
                ],
            }
            if assessment.research
            else None
        ),
        "policy": assessment.policy.model_dump(mode="json") if assessment.policy else None,
    }
    system = SystemMessage(
        content=(
            "You answer questions about a completed credit assessment. Use ONLY the supplied "
            "figures (already correct and final). If the assessment does not contain the "
            "answer, say so. Never invent ratios, a different grade, or a different decision."
        )
    )
    user = HumanMessage(
        content=(
            f"Question:\n{question}\n\nAssessment:\n"
            f"{json.dumps(compact, indent=2, default=str)}\n\nAnswer concisely."
        )
    )
    return get_llm().invoke([system, user]).content


def run_credit_assessment(
    pdf_paths: list[str],
    question: str = "",
    company_name: str = "",
    ticker: str = "",
    search_region: str | None = None,
    enable_web_sentiment: bool = True,
    session: Session | None = None,
    parent_version_id: str | None = None,
    requested_by: str = "local-analyst",
    version: AssessmentVersion | None = None,
    require_human_approval: bool = False,
) -> dict[str, Any]:
    """Assess a credit submission end-to-end and answer an optional question.

    `ticker` (optional) turns on the yfinance fallback that fills any financial data the
    documents lack (and lets the case run with no PDFs at all). `company_name` (optional)
    drives the research agent alongside the docs. Returns the assessment, a human-readable
    reasoning trace, an optional answer, run metrics (latency, approximate LLM-call count),
    and the persisted `version_id`.

    Owns exactly one `AssessmentVersion` row per call — `parent_version_id` set makes this
    a rerun (CASE_STUDY.md §7.1: version, don't overwrite). If `session` is omitted, one is
    opened and committed/closed here (the CLI path); if the caller passes one (the API
    path), this function only flushes — the caller controls the transaction's fate, since
    it may be doing more in the same request than just this assessment.

    `version`, if given, is an already-created, already-committed row (the API's
    background-job path: the route creates it synchronously — status="created" — so it
    can return a `version_id` immediately, then hands the actual pipeline work to a
    background task that calls this function with that row and its own fresh session, a
    different session than the one that created it). When omitted (the CLI path, and the
    API's synchronous helpers that don't run the pipeline at all), a new version is
    created here instead.
    """
    owns_session = session is None
    session = session or next(get_session())
    start = time.time()
    reasoning: list[str] = []
    metrics: dict[str, Any] = {"documents": len(pdf_paths)}

    if version is None:
        version = AssessmentVersion(
            parent_version_id=parent_version_id,
            status="processing",
            company_name=company_name or None,
            ticker=ticker.strip() or None,
            question=question or None,
            enable_web_sentiment=enable_web_sentiment,
            search_region=search_region,
            model_name=LLM_MODEL_NAME,
            embed_model_name=EMBED_MODEL_NAME,
            requested_by=requested_by,
        )
        session.add(version)
        session.flush()
    else:
        version.status = "processing"
        version.model_name = LLM_MODEL_NAME
        version.embed_model_name = EMBED_MODEL_NAME

    try:
        assessment = _run_credit_assessment_body(
            session,
            version,
            pdf_paths,
            question,
            company_name,
            ticker,
            search_region,
            enable_web_sentiment,
            reasoning,
            metrics,
            start,
            require_human_approval,
        )
    # CLI boundary: any failure marks the version failed.
    except Exception as exc:
        version.status = "validation_review"
        set_phase(version.id, "failed", f"{type(exc).__name__}: {exc}")
        if owns_session:
            # A failed flush poisons the transaction — roll back before the
            # failure-status commit, or this raises PendingRollbackError and
            # masks the original error.
            try:
                session.rollback()
            except Exception as rollback_exc:  # noqa: BLE001 — already broken, nothing left to save
                _log.debug("rollback after failure raised: %s", rollback_exc)
            version.status = "validation_review"
            session.add(version)
            session.commit()  # keep the failed version + whatever pages/docs landed
            session.close()
        raise

    if owns_session:
        session.commit()
        session.close()
    else:
        session.flush()

    return {
        "assessment": assessment,
        "answer": version.answer or "",
        "reasoning": reasoning,
        "metrics": metrics,
        "version_id": version.id,
    }


def _run_credit_assessment_body(
    session: Session,
    version: AssessmentVersion,
    pdf_paths: list[str],
    question: str,
    company_name: str,
    ticker: str,
    search_region: str | None,
    enable_web_sentiment: bool,
    reasoning: list[str],
    metrics: dict[str, Any],
    start: float,
    require_human_approval: bool = False,
) -> CreditAssessment:
    """Run the workflow, then attach the reasoning trace and version fields."""
    assessment = assess_pack(
        session,
        version,
        pdf_paths,
        company_name=company_name,
        ticker=ticker,
        search_region=search_region,
        enable_web_sentiment=enable_web_sentiment,
        require_human_approval=require_human_approval,
    )
    scorecard = assessment.scorecard
    research_llm_calls = assessment.research.llm_calls if assessment.research else 0
    critic_extra_calls = (
        max(0, assessment.critique.attempts - 1) if assessment.critique else 0
    )
    metrics["llm_calls"] = (
        (4 if pdf_paths else 0)
        + 1
        + research_llm_calls
        + critic_extra_calls
    )
    yf_items = [
        item
        for item in assessment.line_items
        if (item.source_snippet or "").startswith("yfinance:")
    ]
    metrics["yfinance_line_items"] = len(yf_items)
    recon = assessment.reconciliation
    if recon:
        metrics["yfinance_discrepancies"] = len(recon.discrepancies)
        metrics["ratio_gaps"] = len(recon.ratio_gaps)

    reasoning.append(
        f"**Extraction** → company=`{assessment.company.company_name or '—'}`, "
        f"industry=`{assessment.company.industry or '—'}`, "
        f"line_items={len(assessment.line_items)}, periods={assessment.periods}, "
        f"notes={len(assessment.notes)}, audit_opinion={assessment.company.audit_opinion.value}"
    )
    if ticker.strip():
        if yf_items:
            labels = sorted({item.standardised_label.value for item in yf_items})
            reasoning.append(
                f"**yfinance fallback** → ticker=`{ticker.strip()}`, "
                f"filled {len(yf_items)} cell(s) the documents lacked "
                f"({', '.join(labels)})"
            )
        else:
            reasoning.append(
                f"**yfinance fallback** → ticker=`{ticker.strip()}`: no gaps filled "
                f"(documents already cover every period/line item, or Yahoo returned "
                f"nothing for this ticker)"
            )
        if recon and recon.discrepancies:
            reasoning.append(
                "**Doc vs yfinance discrepancies** (document value kept; review):\n"
                + "\n".join(f"- {row}" for row in recon.discrepancies[:12])
            )
        if recon and recon.ratio_gaps:
            reasoning.append(
                "**Ratios still missing inputs after fallback:**\n"
                + "\n".join(f"- {row}" for row in recon.ratio_gaps[:12])
            )

    _append_research_reasoning(assessment, reasoning)
    latest = assessment.ratios_by_period[-1] if assessment.ratios_by_period else None
    if latest:
        key = [
            "net_debt_to_ebitda",
            "interest_coverage",
            "dscr",
            "current_ratio",
            "ebitda_margin",
            "ocf_to_total_debt",
        ]
        shown = ", ".join(
            f"{name}={latest.ratios[name].value}"
            for name in key
            if latest.ratios.get(name) and latest.ratios[name].value is not None
        )
        reasoning.append(
            f"**Ratios (deterministic, latest {latest.period})** → {shown or '—'}"
        )
    reasoning.append(
        f"**Benchmark (deterministic)** → industry=`{assessment.benchmark.industry_used}`, "
        f"position=`{assessment.benchmark.overall_position}`, "
        f"material_gaps={assessment.benchmark.material_gaps or '—'}"
    )
    reasoning.append(
        f"**Trend (deterministic)** → trajectory=`{assessment.trend.overall_trajectory}`, "
        f"commentary_signal=`{assessment.trend.commentary_signal}`"
    )
    reasoning.append(
        f"**Scorecard (deterministic)** → score={scorecard.normalized_score}/100, "
        f"grade=`{scorecard.grade.value}`, band=`{scorecard.band.value}`, "
        f"PD={scorecard.probability_of_default:.4f}, "
        f"LGD={scorecard.loss_given_default:.2f}, "
        f"EL={scorecard.expected_loss_pct:.4%}, decision=`{scorecard.decision.value}`"
        + (
            f", HARD STOP: {scorecard.hard_stop_reason}"
            if scorecard.hard_stop_reason
            else ""
        )
    )
    if assessment.critique:
        reasoning.append(
            f"**Critic** → passed={assessment.critique.passed}, "
            f"score={assessment.critique.score:.0%}, "
            f"attempts={assessment.critique.attempts}, "
            f"issues={[(issue.rule, issue.severity) for issue in assessment.critique.issues]}"
        )
    if assessment.policy:
        reasoning.append(
            f"**Policy** → autonomy=`{assessment.policy.autonomy_level}`, "
            f"requires_human={assessment.policy.requires_human}, "
            f"reasons={assessment.policy.reasons}, "
            f"allowed_actions={assessment.policy.allowed_actions}"
        )
    if assessment.actions:
        reasoning.append(
            "**Proposed actions** → "
            + ", ".join(action.action for action in assessment.actions)
        )
    if assessment.agent_trace:
        reasoning.append(
            "**Agent trace** → "
            + " → ".join(step.node for step in assessment.agent_trace)
        )

    answer = ""
    if question:
        answer = answer_question(assessment, question)
        metrics["llm_calls"] += 1

    metrics["periods"] = len(assessment.periods)
    metrics["grade"] = scorecard.grade.value
    metrics["band"] = scorecard.band.value
    metrics["decision"] = scorecard.decision.value
    metrics["latency_ms"] = round((time.time() - start) * 1000.0, 2)
    if assessment.research:
        metrics["research_queries"] = assessment.research.queries_run
        metrics["research_pages"] = assessment.research.pages_read
        metrics["research_sufficiency"] = assessment.research.sufficiency_score
        metrics["research_contradictions"] = len(assessment.research.contradictions)

    version.status = "awaiting_review"
    version.answer = answer or None
    version.grade = scorecard.grade.value
    version.band = scorecard.band.value
    version.decision = scorecard.decision.value
    version.probability_of_default = scorecard.probability_of_default
    version.loss_given_default = scorecard.loss_given_default
    version.expected_loss_pct = scorecard.expected_loss_pct
    version.hard_stop_reason = scorecard.hard_stop_reason
    version.latency_ms = metrics["latency_ms"]
    version.llm_call_count = metrics["llm_calls"]
    version.raw_result = assessment.model_dump(mode="json")
    version.reasoning = reasoning
    version.completed_at = datetime.now(timezone.utc)
    # The version was created with whatever name the caller supplied (often blank, or a
    # loosely-typed one like "JPMorgan Chase") — once extraction/yfinance has resolved
    # the actual filed name (e.g. "JPMorgan Chase & Co."), that's what the record should
    # show; fall back to the original input only if resolution found nothing.
    version.company_name = assessment.company.company_name or version.company_name
    set_phase(version.id, "done")
    return assessment


def _append_research_reasoning(
    assessment: CreditAssessment, reasoning: list[str]
) -> None:
    report = assessment.research
    if report is None:
        if assessment.memory and assessment.memory.prior_cases:
            reasoning.append(
                f"**Case memory** → {len(assessment.memory.prior_cases)} prior version(s)"
            )
        return
    reasoning.append(
        f"**Research (agentic)** → questions={len(report.plan.questions)}, "
        f"findings={len(report.findings)}, "
        f"contradictions={len(report.contradictions)}, "
        f"queries={report.queries_run}, pages={report.pages_read}, "
        f"sufficiency={report.sufficiency_score:.0%}, sufficient={report.sufficient}, "
        f"degraded={report.degraded}, iterations={report.iterations}"
    )
    if report.plan.questions:
        answered = sum(
            1
            for question in report.plan.questions
            if question.status.value in ("answered", "partial")
        )
        reasoning.append(
            f"**Research questions** → {answered}/{len(report.plan.questions)} answered; "
            + "; ".join(
                f"{question.id}={question.status.value}"
                for question in report.plan.questions[:10]
            )
        )
    if report.findings:
        reasoning.append(
            "**Research findings** →\n"
            + "\n".join(
                f"- [{finding.severity}/{finding.source_grade}] "
                f"{finding.category}: {finding.claim}"
                for finding in report.findings[:12]
            )
        )
    if report.contradictions:
        reasoning.append(
            "**Research contradictions** →\n"
            + "\n".join(
                f"- {row.topic} (severity={row.severity}, resolved={row.resolved}): "
                f"{row.resolution}"
                for row in report.contradictions
            )
        )
    if report.gaps:
        reasoning.append(
            "**Research gaps** → " + "; ".join(report.gaps[:12])
        )
    if assessment.memory and assessment.memory.prior_cases:
        reasoning.append(
            f"**Case memory** → {len(assessment.memory.prior_cases)} prior version(s): "
            f"{assessment.memory.summary[:600]}"
        )
