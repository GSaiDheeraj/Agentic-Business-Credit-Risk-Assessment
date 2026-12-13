"""Versioned mandatory questions plus LLM-generated case-specific questions.

Policy owns the mandatory bank. The model may add case-specific questions from the
extracted red flags, but it cannot promote its own questions to mandatory status — that
is the governance boundary that keeps a model from quietly redefining the research
standard it is measured against.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..llm_json import safe_json_loads
from ..logconf import get_logger
from ..schemas import (
    CaseMemory,
    CompanyMetadata,
    ResearchPlan,
    ResearchQuestion,
    SentimentDimension,
)
from .red_flags import RedFlag

_log = get_logger()

DEFAULT_BANK_PATH = Path(__file__).with_name("question_bank.json")
MAX_DYNAMIC_QUESTIONS = 4
MAX_QUERIES_PER_QUESTION = 4
MAX_QUESTION_LENGTH = 240
YEAR_LOOKBACK = 1

_DIMENSION_VALUES = {dimension.value for dimension in SentimentDimension}
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def load_question_bank(path: str | Path | None = None) -> dict[str, Any]:
    """Load and minimally validate the versioned mandatory question bank."""
    bank_path = Path(path) if path is not None else DEFAULT_BANK_PATH
    try:
        data = json.loads(bank_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"cannot load research question bank at {bank_path}: {exc}"
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(f"research question bank at {bank_path} has no questions list")
    return data


def build_research_plan(
    seed,
    *,
    llm: Any | None = None,
    bank: dict[str, Any] | None = None,
    red_flags: list[RedFlag] | None = None,
    company: CompanyMetadata | None = None,
    memory: CaseMemory | None = None,
    max_dynamic: int = MAX_DYNAMIC_QUESTIONS,
) -> ResearchPlan:
    """Build the mandatory + case-specific question set for one research run."""
    bank = bank or load_question_bank()
    flags = red_flags or []
    mandatory = [
        _question_from_bank(row, seed)
        for row in bank["questions"]
        if isinstance(row, dict) and row.get("text")
    ]
    dynamic = _generate_dynamic_questions(
        seed,
        mandatory,
        flags,
        company,
        memory,
        llm,
        max_dynamic,
    )
    return ResearchPlan(
        bank_version=str(bank.get("bank_version") or "unknown"),
        company_name=seed.company_name,
        questions=_dedupe_questions(mandatory + dynamic),
        generated_at=datetime.now(timezone.utc),
        rationale=_plan_rationale(mandatory, dynamic, flags),
    )


def generate_followup_queries(
    plan: ResearchPlan,
    gaps: list[str],
    *,
    seed,
    llm: Any | None = None,
) -> dict[str, list[str]]:
    """Ask the model for better queries for weak questions; fall back deterministically."""
    open_questions = [
        question
        for question in plan.questions
        if question.status.value in ("open", "partial", "unanswered")
    ]
    if not open_questions:
        return {}
    if llm is not None:
        proposed = _llm_followups(plan, open_questions, gaps, seed, llm)
        if proposed:
            return proposed
    return {
        question.id: _fallback_queries(question, seed) for question in open_questions
    }


def _question_from_bank(row: dict[str, Any], seed) -> ResearchQuestion:
    """Map one bank row to a research question with placeholders filled."""
    dimension = _dimension(row.get("dimension"))
    return ResearchQuestion(
        id=_slug(str(row.get("id") or row.get("text"))),
        text=str(row["text"]).strip(),
        dimension=dimension,
        rationale=str(row.get("rationale") or "Mandatory policy question."),
        mandatory=True,
        weight=_weight(row.get("weight"), default=1.0),
        queries=_format_queries(row.get("queries"), seed),
    )


def _generate_dynamic_questions(
    seed,
    mandatory: list[ResearchQuestion],
    flags: list[RedFlag],
    company: CompanyMetadata | None,
    memory: CaseMemory | None,
    llm: Any | None,
    max_dynamic: int,
) -> list[ResearchQuestion]:
    """Generate case-specific questions from red flags, with a deterministic fallback."""
    if max_dynamic <= 0:
        return []
    if llm is not None:
        generated = _llm_dynamic_questions(
            seed, mandatory, flags, company, memory, llm, max_dynamic
        )
        if generated:
            return generated
    return _fallback_questions(seed, flags, max_dynamic)


def _llm_dynamic_questions(
    seed,
    mandatory: list[ResearchQuestion],
    flags: list[RedFlag],
    company: CompanyMetadata | None,
    memory: CaseMemory | None,
    llm: Any,
    max_dynamic: int,
) -> list[ResearchQuestion]:
    system = (
        "You are a credit-research planner. Mandatory questions are already fixed by "
        "policy. Add only case-specific public-source questions that would change the "
        "credit view and are not duplicates of the mandatory set. You cannot mark a "
        "question mandatory. Prefer questions that can be answered from public records, "
        "news, regulator notices, filings, or the company's own disclosures. Output ONLY "
        "a JSON list of at most "
        f"{max_dynamic} objects with keys: id, text, dimension, rationale, weight, "
        f"queries (1-3 search queries). dimension must be one of {sorted(_DIMENSION_VALUES)}."
    )
    user = json.dumps(
        {
            "company": _company_context(seed, company),
            "mandatory_questions": [
                {"id": question.id, "text": question.text} for question in mandatory
            ],
            "red_flags": [
                {
                    "code": flag.code,
                    "description": flag.description,
                    "severity": flag.severity,
                }
                for flag in flags
            ],
            "prior_case_memory": memory.summary if memory else "",
            "current_year": datetime.now(timezone.utc).year,
        },
        indent=2,
        default=str,
    )
    try:
        raw = llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        ).content
    except Exception as exc:  # noqa: BLE001 — planning degrades to deterministic fallback
        _log.warning("research planner LLM failed: %s: %s", type(exc).__name__, exc)
        return []
    parsed = safe_json_loads(raw)
    rows = parsed.get("questions") if isinstance(parsed, dict) else parsed
    if not isinstance(rows, list):
        return []
    return _validated_dynamic_rows(rows, seed, max_dynamic)


def _validated_dynamic_rows(
    rows: list[Any], seed, max_dynamic: int
) -> list[ResearchQuestion]:
    out: list[ResearchQuestion] = []
    for row in rows:
        if not isinstance(row, dict) or not str(row.get("text") or "").strip():
            continue
        text = str(row["text"]).strip()[:MAX_QUESTION_LENGTH]
        question_id = "dynamic_" + _slug(str(row.get("id") or text))
        out.append(
            ResearchQuestion(
                id=question_id,
                text=text,
                dimension=_dimension(row.get("dimension")),
                rationale=str(
                    row.get("rationale") or "Model-proposed case-specific question."
                ),
                mandatory=False,
                weight=_weight(row.get("weight"), default=1.0),
                queries=_format_queries(row.get("queries"), seed) or [text],
            )
        )
        if len(out) >= max_dynamic:
            break
    return out


def _fallback_questions(
    seed, flags: list[RedFlag], max_dynamic: int
) -> list[ResearchQuestion]:
    """Deterministic case-specific questions when the planner model is unavailable."""
    out: list[ResearchQuestion] = []
    seen_codes: set[str] = set()
    for flag in flags:
        if flag.code in seen_codes:
            continue
        seen_codes.add(flag.code)
        text = _fallback_question_text(seed.company_name, flag)
        out.append(
            ResearchQuestion(
                id="dynamic_" + _slug(flag.code),
                text=text,
                dimension=_flag_dimension(flag.code),
                rationale=f"Derived from red flag: {flag.description}",
                mandatory=False,
                weight=2.0 if flag.severity == "high" else 1.0,
                queries=[f"{seed.company_name} {flag.code.replace('_', ' ')}", text],
            )
        )
        if len(out) >= max_dynamic:
            break
    return out


def _fallback_question_text(company_name: str, flag: RedFlag) -> str:
    if flag.code == "negative_equity":
        return (
            f"Why does {company_name} have negative equity, and is there any disclosed "
            "recapitalisation, shareholder support, or insolvency proceeding?"
        )
    if flag.code == "liquidity_pressure":
        return (
            f"Has {company_name} disclosed any liquidity event, covenant waiver, or "
            "short-term funding pressure?"
        )
    if flag.code == "high_leverage":
        return (
            f"Has {company_name} announced any deleveraging, refinancing, or lender "
            "forbearance that affects its debt service capacity?"
        )
    if flag.code == "net_loss":
        return f"Has {company_name} announced a turnaround plan or further losses?"
    if flag.code == "negative_operating_cash_flow":
        return f"Has {company_name} disclosed a cash-flow shortfall or emergency financing?"
    if flag.code == "revenue_decline":
        return f"What is driving the revenue decline at {company_name}, and is it structural?"
    if flag.code == "audit_opinion":
        return f"Has {company_name} disclosed the detail behind its audit qualification or opinion?"
    if flag.code == "going_concern":
        return f"Has {company_name} disclosed a going-concern doubt, rescue financing, or insolvency filing?"
    if flag.code == "disclosed_litigation":
        return f"What are the material legal proceedings involving {company_name} and their potential loss?"
    if flag.code == "contingent_obligations":
        return f"Are there guarantees or contingent obligations that could crystallise for {company_name}?"
    if flag.code == "refinancing_need":
        return f"Has {company_name} disclosed refinancing risk, maturity walls, or lender negotiations?"
    if flag.code == "risk_commentary":
        return f"What specific risks did {company_name} management flag in its latest commentary?"
    if flag.code == "prior_assessment":
        return f"What has changed at {company_name} since its prior credit assessment?"
    return f"What public evidence explains this risk at {company_name}: {flag.description}?"


def _flag_dimension(code: str) -> SentimentDimension:
    if code in {
        "audit_opinion",
        "going_concern",
        "risk_commentary",
        "contingent_obligations",
    }:
        return SentimentDimension.GOVERNANCE
    if code in {
        "negative_equity",
        "liquidity_pressure",
        "high_leverage",
        "refinancing_need",
    }:
        return SentimentDimension.CREDIT_DISTRESS
    if code == "revenue_decline":
        return SentimentDimension.FINANCIAL_PERFORMANCE
    return SentimentDimension.ADVERSE


def _llm_followups(
    plan: ResearchPlan,
    open_questions: list[ResearchQuestion],
    gaps: list[str],
    seed,
    llm: Any,
) -> dict[str, list[str]]:
    system = (
        "You improve search queries for a credit-research agent. For each weak question, "
        "return 1-2 NEW queries likely to surface primary or high-quality sources. Do not "
        "repeat queries already used. Output ONLY a JSON object mapping question id to a "
        "list of query strings."
    )
    user = json.dumps(
        {
            "company": seed.company_name,
            "country": seed.country,
            "industry": seed.industry,
            "gaps": gaps,
            "questions": [
                {
                    "id": question.id,
                    "text": question.text,
                    "status": question.status.value,
                    "answer": question.answer[:600],
                    "used_queries": question.queries,
                }
                for question in open_questions
            ],
        },
        indent=2,
    )
    try:
        raw = llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        ).content
    except Exception as exc:  # noqa: BLE001 — follow-up planning is best-effort
        _log.warning("research follow-up LLM failed: %s: %s", type(exc).__name__, exc)
        return {}
    parsed = safe_json_loads(raw)
    if not isinstance(parsed, dict):
        return {}
    allowed_ids = {question.id for question in open_questions}
    out: dict[str, list[str]] = {}
    for question_id, queries in parsed.items():
        if question_id not in allowed_ids or not isinstance(queries, list):
            continue
        cleaned = _clean_queries(queries)
        if cleaned:
            out[question_id] = cleaned[:2]
    return out


def _fallback_queries(question: ResearchQuestion, seed) -> list[str]:
    year = datetime.now(timezone.utc).year
    dimension_terms = question.dimension.value.replace("_", " ")
    variants = [
        f"{seed.company_name} {dimension_terms} {year}",
        f"{seed.company_name} {question.text[:120]}",
    ]
    return _clean_queries(variants)


def _format_queries(raw_queries: Any, seed) -> list[str]:
    if not isinstance(raw_queries, list):
        return []
    values = {
        "company": seed.company_name,
        "country": seed.country or "",
        "industry": seed.industry or "",
        "ticker": seed.ticker or "",
        "aliases": " OR ".join(seed.aliases),
        "year": str(datetime.now(timezone.utc).year),
        "lookback_year": str(datetime.now(timezone.utc).year - YEAR_LOOKBACK),
    }
    formatted = []
    for template in raw_queries:
        if not isinstance(template, str):
            continue
        try:
            rendered = template.format_map(_SafeFormat(values))
        except (KeyError, ValueError):
            rendered = template
        cleaned = _clean_query(rendered)
        if cleaned:
            formatted.append(cleaned)
    return formatted[:MAX_QUERIES_PER_QUESTION]


class _SafeFormat(dict):
    """Format mapping that leaves unknown placeholders empty instead of raising."""

    def __missing__(self, key: str) -> str:
        return ""


def _clean_query(query: str) -> str:
    return re.sub(r"\s+", " ", query).strip()


def _clean_queries(queries: list[Any]) -> list[str]:
    return [cleaned for item in queries if (cleaned := _clean_query(str(item)))]


def _dedupe_questions(questions: list[ResearchQuestion]) -> list[ResearchQuestion]:
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    out: list[ResearchQuestion] = []
    for question in questions:
        text_key = _slug(question.text)[:80]
        if question.id in seen_ids or text_key in seen_text:
            continue
        seen_ids.add(question.id)
        seen_text.add(text_key)
        out.append(question)
    return out


def _plan_rationale(
    mandatory: list[ResearchQuestion],
    dynamic: list[ResearchQuestion],
    flags: list[RedFlag],
) -> str:
    return (
        f"{len(mandatory)} mandatory policy question(s), "
        f"{len(dynamic)} case-specific question(s) from {len(flags)} red flag(s)."
    )


def _company_context(seed, company: CompanyMetadata | None) -> dict[str, Any]:
    return {
        "company_name": seed.company_name,
        "country": seed.country or (company.country if company else None),
        "industry": seed.industry or (company.industry if company else None),
        "ticker": seed.ticker,
        "audit_opinion": company.audit_opinion.value if company else None,
        "management_commentary": (company.management_commentary or "")[:500]
        if company
        else "",
    }


def _dimension(value: Any) -> SentimentDimension:
    try:
        return SentimentDimension(str(value or "").lower())
    except ValueError:
        return SentimentDimension.GENERAL_NEWS


def _weight(value: Any, default: float) -> float:
    try:
        return max(0.1, min(5.0, float(value)))
    except (TypeError, ValueError):
        return default


def _slug(value: str) -> str:
    return _SLUG_RE.sub("_", value.lower()).strip("_")[:80] or "question"
