"""Document extraction, market-data enrichment, and deterministic scoring stages.

These are the reusable pipeline primitives the supervisor composes. Keeping them out of
`agent_graph.py` means the graph nodes and the public entry points share one
implementation instead of growing two copies of the credit pipeline.
"""

from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from .benchmarks import analyse_trends, benchmark_ratios
from .db.models import AssessmentDocument
from .db.page_index import PgPageIndex
from .db.persist import (
    persist_line_items,
    persist_memo,
    persist_rating_factors,
    persist_ratios,
)
from .db.session import get_session
from .doc_index import load_pack_as_pages
from .extraction import (
    extract_company_metadata,
    extract_facility_request,
    extract_line_items,
    extract_notes,
)
from .logconf import get_logger
from .marketdata import fetch_fundamentals, yfinance_available
from .ratios import UNIT_MULTIPLIERS, compute_ratios, group_by_period
from .schemas import (
    CaseMemory,
    CompanyMetadata,
    CreditAssessment,
    DataReconciliation,
    FacilityRequest,
    FinancialRatios,
    LineItem,
    NoteItem,
    ResearchReport,
    StandardLabel,
    WebSentimentResult,
)
from .scoring import score_case
from .status_tracker import set_phase
from .tools import make_tools

_log = get_logger()
MAX_PARALLEL_EXTRACTORS = 4
_META_BACKFILL_FIELDS = (
    "company_name",
    "industry",
    "sub_industry",
    "country",
    "employee_count",
    "reporting_currency",
)


@dataclass
class ExtractedPack:
    """What the document-extraction stage produced."""

    company: CompanyMetadata = field(default_factory=CompanyMetadata)
    line_items: list[LineItem] = field(default_factory=list)
    notes: list[NoteItem] = field(default_factory=list)
    facility: FacilityRequest = field(default_factory=FacilityRequest)
    documents_indexed: int = 0


@dataclass
class EnrichedPack:
    """The extracted pack after the optional market-data fallback and cross-check."""

    company: CompanyMetadata
    line_items: list[LineItem]
    notes: list[NoteItem]
    facility: FacilityRequest
    reconciliation: DataReconciliation
    yfinance_items: list[LineItem] = field(default_factory=list)
    documents_indexed: int = 0


def extract_documents(
    session: Session, version_id: str, pdf_paths: list[str]
) -> ExtractedPack:
    """Index the submission pack and run the four grounded extractors in parallel."""
    if not pdf_paths:
        _log.info("documents: none supplied — relying on yfinance fundamentals")
        return ExtractedPack()

    set_phase(version_id, "indexing_documents", f"{len(pdf_paths)} document(s)")
    documents = _persist_documents(session, version_id, pdf_paths)
    pages = load_pack_as_pages(pdf_paths)
    page_index = PgPageIndex(session, version_id)
    for filename, document in documents.items():
        doc_pages = [page for page in pages if page.doc_name == filename]
        document.page_count = len(doc_pages)
        page_index.ingest(doc_pages, document_id=document.id)
    # Parallel extractors open their own sessions/connections, so these rows must be
    # committed (not merely flushed) before they run.
    session.commit()

    set_phase(version_id, "extracting_financials", "company/line-items/notes/facility")
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_EXTRACTORS) as executor:
        futures = {
            executor.submit(
                _run_extractor, version_id, extract_company_metadata
            ): "company",
            executor.submit(
                _run_extractor, version_id, extract_line_items
            ): "line_items",
            executor.submit(_run_extractor, version_id, extract_notes): "notes",
            executor.submit(
                _run_extractor, version_id, extract_facility_request
            ): "facility",
        }
        results: dict[str, Any] = {}
        for future in as_completed(futures):
            results[futures[future]] = future.result()

    pack = ExtractedPack(
        company=results["company"],
        line_items=results["line_items"],
        notes=results["notes"],
        facility=results["facility"] or FacilityRequest(),
        documents_indexed=len(documents),
    )
    _log.info(
        "documents: extracted %d line item(s) over periods %s; company=%r",
        len(pack.line_items),
        sorted({item.period for item in pack.line_items}),
        pack.company.company_name,
    )
    return pack


def enrich_with_market_data(pack: ExtractedPack, ticker: str) -> EnrichedPack:
    """Fill missing (line item, period) cells from yfinance and cross-check documents."""
    ticker = ticker.strip()
    reconciliation = DataReconciliation(
        ticker=ticker or None,
        yfinance_attempted=bool(ticker),
        yfinance_available=yfinance_available(),
        doc_line_items=len(pack.line_items),
    )
    company = pack.company
    line_items = list(pack.line_items)
    yfinance_items: list[LineItem] = []
    if not ticker:
        return EnrichedPack(
            company=company,
            line_items=line_items,
            notes=pack.notes,
            facility=pack.facility,
            reconciliation=reconciliation,
            documents_indexed=pack.documents_indexed,
        )
    if not yfinance_available():
        reconciliation.notes.append(
            "yfinance library not installed — fallback skipped (pip install yfinance)."
        )
        return EnrichedPack(
            company=company,
            line_items=line_items,
            notes=pack.notes,
            facility=pack.facility,
            reconciliation=reconciliation,
            documents_indexed=pack.documents_indexed,
        )

    try:
        yfinance_items, yfinance_metadata = fetch_fundamentals(ticker)
    # Optional enrichment: any fetch failure degrades to documents-only.
    except Exception as exc:  # noqa: BLE001
        _log.warning("yfinance: fetch failed for %s: %s", ticker, exc)
        yfinance_items, yfinance_metadata = [], CompanyMetadata()

    reconciliation.yfinance_line_items = len(yfinance_items)
    if yfinance_items:
        reconciliation.discrepancies = cross_check(line_items, yfinance_items)
        line_items = merge_yfinance_items(line_items, yfinance_items)
        filled = [
            item
            for item in line_items
            if (item.source_snippet or "").startswith("yfinance:")
        ]
        reconciliation.cells_filled_from_yfinance = len(filled)
        reconciliation.filled = [
            f"{item.standardised_label.value} [{item.period}] = {item.value:,.0f}"
            for item in filled
            if item.value is not None
        ]
        for item in filled:
            _log.info(
                "FILLED from yfinance: %s [%s] = %s",
                item.standardised_label.value,
                item.period,
                item.value,
            )
        if not filled:
            _log.info("yfinance: no gaps to fill — documents already cover every cell")
    company = merge_metadata(company, yfinance_metadata)
    return EnrichedPack(
        company=company,
        line_items=line_items,
        notes=pack.notes,
        facility=pack.facility,
        reconciliation=reconciliation,
        yfinance_items=yfinance_items,
        documents_indexed=pack.documents_indexed,
    )


def build_assessment(
    pack: EnrichedPack,
    *,
    web_sentiment: WebSentimentResult | None = None,
    research: ResearchReport | None = None,
    memory: CaseMemory | None = None,
) -> CreditAssessment:
    """Run the deterministic engine and assemble the top-level assessment."""
    periods, ratios_by_period = compute_ratios(pack.line_items)
    latest = ratios_by_period[-1] if ratios_by_period else None
    benchmark = benchmark_ratios(
        latest or FinancialRatios(period="—"), pack.company.industry
    )
    trend = analyse_trends(
        periods, ratios_by_period, pack.company.management_commentary
    )
    scorecard = score_case(
        ratios_by_period,
        benchmark,
        trend,
        pack.company,
        pack.notes,
        latest_revenue=_latest_revenue(pack.line_items, periods),
        web_sentiment=web_sentiment,
    )
    pack.reconciliation.ratio_gaps = ratio_gaps(
        pack.line_items, ratios_by_period, pack.yfinance_items
    )
    _log.info(
        "RECONCILIATION: doc_items=%d, yfinance_items=%d, filled=%d, "
        "discrepancies=%d, ratio_gaps=%d",
        pack.reconciliation.doc_line_items,
        pack.reconciliation.yfinance_line_items,
        pack.reconciliation.cells_filled_from_yfinance,
        len(pack.reconciliation.discrepancies),
        len(pack.reconciliation.ratio_gaps),
    )
    return CreditAssessment(
        company=pack.company,
        facility=pack.facility,
        line_items=pack.line_items,
        notes=pack.notes,
        periods=periods,
        ratios_by_period=ratios_by_period,
        benchmark=benchmark,
        trend=trend,
        scorecard=scorecard,
        web_sentiment=web_sentiment,
        reconciliation=pack.reconciliation,
        research=research,
        memory=memory,
    )


def persist_assessment(
    session: Session, version_id: str, assessment: CreditAssessment
) -> None:
    """Persist the assessment's child rows; the caller owns the version transaction."""
    persist_line_items(session, version_id, assessment.line_items)
    persist_ratios(session, version_id, assessment.ratios_by_period)
    persist_rating_factors(session, version_id, assessment.scorecard.factors)
    persist_memo(session, version_id, assessment.memo)


def merge_yfinance_items(
    doc_items: list[LineItem], yf_items: list[LineItem]
) -> list[LineItem]:
    """Add yfinance items only for (label, period) cells the documents do not cover."""
    doc_period_by_year: dict[str, str] = {}
    for item in doc_items:
        year = year_of(item.period)
        if year and year not in doc_period_by_year:
            doc_period_by_year[year] = item.period

    present = {
        (item.standardised_label, item.period)
        for item in doc_items
        if item.value is not None
    }
    added: list[LineItem] = []
    for item in yf_items:
        if item.standardised_label == StandardLabel.OTHER:
            continue
        year = year_of(item.period)
        canonical_period = (
            doc_period_by_year.get(year, item.period) if year else item.period
        )
        if (item.standardised_label, canonical_period) in present:
            continue
        if canonical_period != item.period:
            item = item.model_copy(update={"period": canonical_period})
        added.append(item)
    return doc_items + added


def merge_metadata(
    doc_meta: CompanyMetadata, yf_meta: CompanyMetadata
) -> CompanyMetadata:
    """Fill only metadata fields the documents left blank, from yfinance."""
    merged = doc_meta.model_copy()
    for field_name in _META_BACKFILL_FIELDS:
        if getattr(merged, field_name, None) in (None, "") and getattr(
            yf_meta, field_name, None
        ) not in (None, ""):
            setattr(merged, field_name, getattr(yf_meta, field_name))
            _log.info(
                "metadata: backfilled %s from yfinance -> %r",
                field_name,
                getattr(merged, field_name),
            )
    return merged


def cross_check(doc_items: list[LineItem], yf_items: list[LineItem]) -> list[str]:
    """Compare document figures against yfinance for the same (label, year)."""
    try:
        tolerance = float(os.getenv("YF_DISCREPANCY_TOL", "0.02"))
    except (TypeError, ValueError):
        tolerance = 0.02
    doc_cells: dict[tuple, tuple[float, str]] = {}
    for item in doc_items:
        value = normalised_value(item)
        year = year_of(item.period)
        if value is not None and year:
            doc_cells.setdefault((item.standardised_label, year), (value, item.period))

    discrepancies: list[str] = []
    for item in yf_items:
        if item.standardised_label == StandardLabel.OTHER or item.value is None:
            continue
        year = year_of(item.period)
        key = (item.standardised_label, year)
        if not year or key not in doc_cells:
            continue
        document_value, document_period = doc_cells[key]
        denominator = max(abs(document_value), abs(item.value), 1.0)
        difference = (item.value - document_value) / denominator
        if abs(difference) > tolerance:
            message = (
                f"{item.standardised_label.value} [{document_period}]: "
                f"document={document_value:,.0f} vs yfinance={item.value:,.0f} "
                f"({difference:+.1%})"
            )
            discrepancies.append(message)
            _log.warning("DISCREPANCY %s", message)
    return discrepancies


def ratio_gaps(
    line_items: list[LineItem],
    ratios_by_period: list[FinancialRatios],
    yf_items: list[LineItem],
) -> list[str]:
    """List ratios that could not be computed and the inputs they still lack."""
    present_by_year: dict[str | None, set] = {}
    for item in line_items:
        if item.value is not None:
            present_by_year.setdefault(year_of(item.period), set()).add(
                item.standardised_label.value
            )
    yf_label_years = {
        (item.standardised_label.value, year_of(item.period))
        for item in yf_items
        if item.value is not None
    }
    gaps: list[str] = []
    for period_ratios in ratios_by_period:
        year = year_of(period_ratios.period)
        present = present_by_year.get(year, set())
        for name, ratio in period_ratios.ratios.items():
            if ratio.value is not None:
                continue
            missing = [label for label in ratio.inputs_used if label not in present]
            if not missing:
                continue
            in_yfinance = [
                label for label in missing if (label, year) in yf_label_years
            ]
            suffix = (
                f" (yfinance HAS {in_yfinance} — check label mapping / period alignment)"
                if in_yfinance
                else " (not in documents or yfinance)"
            )
            gaps.append(f"{name} [{period_ratios.period}]: missing {missing}{suffix}")
    return gaps


def year_of(period: str) -> str | None:
    """Extract a four-digit year from a period label."""
    match = re.search(r"(\d{4})", period or "")
    return match.group(1) if match else None


def normalised_value(item: LineItem) -> float | None:
    """Unit-normalise a line item's value to absolute units for comparison."""
    if item.value is None:
        return None
    return item.value * UNIT_MULTIPLIERS.get(item.unit, 1.0)


def _latest_revenue(line_items: list[LineItem], periods: list[str]) -> float | None:
    if not periods:
        return None
    grouped = group_by_period(line_items)
    latest = grouped.get(periods[-1], {})
    got = latest.get(StandardLabel.REVENUE)
    return got[0] if got else None


def _persist_documents(
    session: Session, version_id: str, pdf_paths: list[str]
) -> dict[str, AssessmentDocument]:
    documents: dict[str, AssessmentDocument] = {}
    for path in pdf_paths:
        filename = os.path.basename(path)
        with open(path, "rb") as file:
            content = file.read()
        document = AssessmentDocument(
            assessment_version_id=version_id,
            filename=filename,
            storage_uri=str(Path(path).resolve()),
            sha256_hash=hashlib.sha256(content).hexdigest(),
        )
        session.add(document)
        documents[filename] = document
    session.flush()
    return documents


def _run_extractor(version_id: str, extractor):
    session = next(get_session())
    try:
        return extractor(make_tools(PgPageIndex(session, version_id)))
    finally:
        session.close()
