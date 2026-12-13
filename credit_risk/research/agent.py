"""The research agent: plan questions, search, read, grade, detect conflicts, decide.

This is a real bounded agent loop rather than a fixed query template:

1. build a plan from mandatory policy questions plus case-specific questions;
2. run the planned searches across web and news, then read the most promising pages;
3. grade every source deterministically and ask the model to answer each question
   strictly from that evidence;
4. detect contradictions across answers, score sufficiency, and either stop or generate
   follow-up queries and go around again.

The model decides what to ask and what the evidence means. Python owns source quality,
citation validation, contradiction policy, and the stop rule.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import get_llm
from ..llm_json import safe_json_loads
from ..logconf import get_logger
from ..osint.search import fetch_page_text, news_search, web_search
from ..schemas import (
    CaseMemory,
    CompanyMetadata,
    CompanySeed,
    EvidenceStance,
    FacilityRequest,
    LineItem,
    NoteItem,
    ResearchContradiction,
    ResearchFinding,
    ResearchPlan,
    ResearchQuestion,
    ResearchQuestionStatus,
    ResearchReport,
    SentimentDimension,
    WebEvidenceItem,
)
from .contradictions import detect_contradictions
from .grading import canonical_url, grade_source, select_excerpt
from .questions import (
    MAX_DYNAMIC_QUESTIONS,
    build_research_plan,
    generate_followup_queries,
)
from .red_flags import RedFlag, derive_red_flags
from .sufficiency import evaluate_sufficiency

_log = get_logger()

DEFAULT_MAX_ITERATIONS = 2
DEFAULT_MAX_RESULTS = 4
DEFAULT_QUERIES_PER_QUESTION = 2
DEFAULT_MAX_PAGES = 2
DEFAULT_MAX_QUESTION_QUERIES = 6
MIN_MATCH_SCORE = 0.20
SEARCH_ATTEMPTS = 2
SEARCH_RETRY_SECONDS = 0.4
VALID_STATUSES = {status.value for status in ResearchQuestionStatus}
VALID_STANCES = {stance.value for stance in EvidenceStance}
NEWS_DIMENSIONS = {
    SentimentDimension.GENERAL_NEWS,
    SentimentDimension.FINANCIAL_PERFORMANCE,
    SentimentDimension.ADVERSE,
    SentimentDimension.CREDIT_DISTRESS,
}
RISK_CATEGORIES = {
    "fraud",
    "litigation",
    "regulatory",
    "sanctions",
    "default",
    "distress",
    "governance",
    "accounting",
    "insolvency",
    "other",
}


@dataclass(frozen=True)
class ResearchBudget:
    """Hard caps on the research loop; every one is intentional cost/risk control."""

    max_iterations: int = DEFAULT_MAX_ITERATIONS
    max_results_per_query: int = DEFAULT_MAX_RESULTS
    queries_per_question: int = DEFAULT_QUERIES_PER_QUESTION
    max_pages_per_question: int = DEFAULT_MAX_PAGES
    max_question_queries: int = DEFAULT_MAX_QUESTION_QUERIES
    max_dynamic_questions: int = MAX_DYNAMIC_QUESTIONS
    sufficiency_threshold: float = 0.70


@dataclass
class _QuestionScope:
    findings: list[ResearchFinding]
    contradictions: list[ResearchContradiction]
    gaps: list[str]


class ResearchAgent:
    """One bounded, auditable research run for one borrower."""

    def __init__(
        self,
        seed: CompanySeed,
        *,
        llm: Any | None = None,
        company: CompanyMetadata | None = None,
        line_items: list[LineItem] | None = None,
        notes: list[NoteItem] | None = None,
        facility: FacilityRequest | None = None,
        memory: CaseMemory | None = None,
        red_flags: list[RedFlag] | None = None,
        budget: ResearchBudget | None = None,
        bank: dict[str, Any] | None = None,
        web_search_fn: Callable[..., list[dict]] = web_search,
        news_search_fn: Callable[..., list[dict]] = news_search,
        read_page_fn: Callable[..., str] = fetch_page_text,
    ) -> None:
        self.seed = seed
        self.llm = llm if llm is not None else get_llm()
        self.company = company
        self.memory = memory
        self.budget = budget or ResearchBudget()
        self.bank = bank
        self._web_search = web_search_fn
        self._news_search = news_search_fn
        self._read_page = read_page_fn
        self._red_flags = red_flags
        self._line_items = line_items or []
        self._notes = notes or []
        self._facility = facility or FacilityRequest()
        self._evidence: dict[str, WebEvidenceItem] = {}
        self._question_urls: dict[str, list[str]] = {}
        self._used_queries: dict[str, set[str]] = {}
        self._scopes: dict[str, _QuestionScope] = {}
        self._query_cache: dict[tuple[str, str], list[dict]] = {}
        self._read_urls: set[str] = set()
        self._queries_run = 0
        self._pages_read = 0
        self._llm_calls = 0
        self._degraded = False
        self._started_at = datetime.now(timezone.utc)

    def run(self) -> ResearchReport:
        """Run the bounded plan → search → answer → sufficiency loop."""
        plan = self._build_plan()
        iterations = 0
        max_iterations = max(1, self.budget.max_iterations)
        for iteration in range(1, max_iterations + 1):
            iterations = iteration
            self._run_iteration(plan)
            findings, contradictions = self._aggregate(plan)
            sufficiency = evaluate_sufficiency(
                plan,
                findings,
                contradictions,
                self._evidence,
                threshold=self.budget.sufficiency_threshold,
            )
            if sufficiency.sufficient or iteration >= max_iterations:
                break
            if not self._expand_queries(plan, sufficiency.gaps):
                break

        findings, contradictions = self._aggregate(plan)
        sufficiency = evaluate_sufficiency(
            plan,
            findings,
            contradictions,
            self._evidence,
            threshold=self.budget.sufficiency_threshold,
        )
        gaps = self._combine_gaps(plan, sufficiency.gaps)
        return ResearchReport(
            seed=self.seed,
            plan=plan,
            findings=findings,
            contradictions=contradictions,
            evidence=sorted(
                self._evidence.values(),
                key=lambda item: item.grade.quality_score,
                reverse=True,
            ),
            gaps=gaps,
            summary=self._summary(plan, findings, contradictions, sufficiency.score),
            sufficiency_score=sufficiency.score,
            sufficient=sufficiency.sufficient,
            iterations=iterations,
            queries_run=self._queries_run,
            pages_read=self._pages_read,
            llm_calls=self._llm_calls,
            degraded=self._degraded,
            started_at=self._started_at,
            finished_at=datetime.now(timezone.utc),
        )

    def _build_plan(self) -> ResearchPlan:
        flags = self._red_flags
        if flags is None:
            flags = derive_red_flags(
                self.company or CompanyMetadata(),
                self._line_items,
                self._notes,
                self._facility,
                self.memory,
            )
        return build_research_plan(
            self.seed,
            llm=self.llm,
            bank=self.bank,
            red_flags=flags,
            company=self.company,
            memory=self.memory,
            max_dynamic=self.budget.max_dynamic_questions,
        )

    def _run_iteration(self, plan: ResearchPlan) -> None:
        for question in plan.questions:
            if (
                question.status == ResearchQuestionStatus.ANSWERED
                and question.confidence == "high"
            ):
                continue
            self._research_question(question)

    def _research_question(self, question: ResearchQuestion) -> None:
        queries = self._queries_for(question)
        question.attempts += 1
        for query in queries:
            self._collect_query(question, query)
        evidence = self._ranked_evidence(question)
        self._read_top_pages(question, evidence)
        evidence = self._ranked_evidence(question)
        if not evidence:
            self._set_unanswered(
                question, "No public results were retrieved for this question."
            )
            return
        self._analyse(question, evidence)

    def _queries_for(self, question: ResearchQuestion) -> list[str]:
        used = self._used_queries.setdefault(question.id, set())
        remaining = max(0, self.budget.max_question_queries - len(used))
        available = [query for query in question.queries if query not in used]
        selected = available[: min(self.budget.queries_per_question, remaining)]
        if not selected and not used and remaining > 0:
            selected = [question.text]
        used.update(selected)
        return selected

    def _collect_query(self, question: ResearchQuestion, query: str) -> None:
        search_kinds = [("web", self._web_search)]
        if question.dimension in NEWS_DIMENSIONS:
            search_kinds.append(("news", self._news_search))
        for kind, search_fn in search_kinds:
            rows = self._search_cached(kind, search_fn, query)
            for row in rows:
                self._add_result(question, query, row)

    def _search_cached(
        self, kind: str, search_fn: Callable[..., list[dict]], query: str
    ) -> list[dict]:
        cache_key = (kind, query)
        if cache_key in self._query_cache:
            return self._query_cache[cache_key]
        self._queries_run += 1
        rows: list[dict] = []
        last_error: Exception | None = None
        for attempt in range(1, SEARCH_ATTEMPTS + 1):
            try:
                kwargs: dict[str, Any] = {
                    "max_results": self.budget.max_results_per_query
                }
                if self.seed.search_region:
                    kwargs["region"] = self.seed.search_region
                try:
                    rows = search_fn(query, **kwargs)
                except TypeError:
                    # Injected search doubles may only accept the query/max_results.
                    kwargs.pop("region", None)
                    rows = search_fn(query, **kwargs)
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001 — one failed query must not stop the run
                last_error = exc
                if attempt < SEARCH_ATTEMPTS:
                    time.sleep(SEARCH_RETRY_SECONDS * attempt)
        if last_error is not None:
            _log.warning("research search failed (%s, %r): %s", kind, query, last_error)
            self._degraded = True
            rows = []
        normalised = [row for row in (rows or []) if isinstance(row, dict)]
        self._query_cache[cache_key] = normalised
        return normalised

    def _add_result(self, question: ResearchQuestion, query: str, row: dict) -> None:
        url = canonical_url(row.get("url"))
        if not url:
            return
        existing = self._evidence.get(url)
        if existing is None:
            existing = WebEvidenceItem(
                dimension=question.dimension,
                query=query,
                title=row.get("title"),
                url=url,
                snippet=(row.get("snippet") or "").strip() or None,
                source=str(row.get("source") or "web"),
                published=row.get("published"),
                publisher=row.get("publisher"),
                question_id=question.id,
                grade=grade_source(
                    self.seed,
                    title=row.get("title"),
                    url=url,
                    snippet=row.get("snippet"),
                    published=row.get("published"),
                ),
            )
            self._evidence[url] = existing
        self._question_urls.setdefault(question.id, [])
        if url not in self._question_urls[question.id]:
            self._question_urls[question.id].append(url)
        if row.get("published") and not existing.published:
            existing.published = row["published"]
            existing.grade = grade_source(
                self.seed,
                title=existing.title,
                url=url,
                snippet=existing.snippet,
                published=existing.published,
                excerpt=existing.excerpt,
            )

    def _read_top_pages(
        self, question: ResearchQuestion, evidence: list[WebEvidenceItem]
    ) -> None:
        read_count = 0
        for item in evidence:
            if read_count >= self.budget.max_pages_per_question:
                break
            url = canonical_url(item.url)
            if not url or url in self._read_urls or not url.startswith("http"):
                continue
            self._read_urls.add(url)
            read_count += 1
            self._pages_read += 1
            try:
                text = self._read_page(url)
            except Exception as exc:  # noqa: BLE001 — page reading is best-effort
                _log.debug("research page read failed for %r: %s", url, exc)
                text = ""
            if text:
                item.excerpt = select_excerpt(text, self.seed)
                item.grade = grade_source(
                    self.seed,
                    title=item.title,
                    url=url,
                    snippet=item.snippet,
                    published=item.published,
                    excerpt=item.excerpt,
                )

    def _analyse(
        self, question: ResearchQuestion, evidence: list[WebEvidenceItem]
    ) -> None:
        prompt = _evidence_prompt(question, evidence)
        system = SystemMessage(content=_ANALYST_SYSTEM_PROMPT)
        user = HumanMessage(content=prompt)
        try:
            raw = self.llm.invoke([system, user]).content
            self._llm_calls += 1
        except Exception as exc:  # noqa: BLE001 — research degrades, assessment continues
            _log.warning("research analysis failed for %s: %s", question.id, exc)
            self._degraded = True
            self._set_unanswered(
                question, f"Research analysis failed: {type(exc).__name__}."
            )
            return
        parsed = safe_json_loads(raw)
        if not isinstance(parsed, dict):
            self._set_unanswered(question, "Research answer was not valid JSON.")
            return
        self._apply_analysis(question, evidence, parsed)

    def _apply_analysis(
        self,
        question: ResearchQuestion,
        evidence: list[WebEvidenceItem],
        parsed: dict[str, Any],
    ) -> None:
        url_by_index = {index: item.url for index, item in enumerate(evidence, start=1)}
        allowed_urls = {canonical_url(url) for url in url_by_index.values()}
        cited = _citation_urls(parsed.get("citations"), url_by_index, allowed_urls)
        findings = self._parse_findings(
            question, parsed.get("findings"), url_by_index, allowed_urls
        )
        cited.extend(url for finding in findings for url in finding.citations)
        cited = _unique(cited)
        status = str(parsed.get("status") or "").lower()
        answer = str(parsed.get("answer") or "").strip()
        confidence = str(parsed.get("confidence") or "low").lower()
        if status not in VALID_STATUSES:
            status = (
                ResearchQuestionStatus.PARTIAL.value
                if cited
                else ResearchQuestionStatus.UNANSWERED.value
            )
        if status == ResearchQuestionStatus.ANSWERED.value and not cited:
            status = ResearchQuestionStatus.PARTIAL.value
        if confidence not in ("low", "medium", "high"):
            confidence = "low"
        question.status = ResearchQuestionStatus(status)
        question.answer = answer[:1200]
        question.confidence = confidence
        question.evidence_urls = cited
        scope = self._scope(question.id)
        scope.findings = _dedupe_findings(scope.findings + findings)
        declared = self._parse_declared(
            parsed.get("contradictions"), url_by_index, allowed_urls
        )
        scope.contradictions = _dedupe_contradictions(scope.contradictions + declared)
        scope.gaps = [
            str(gap) for gap in (parsed.get("gaps") or []) if str(gap).strip()
        ]

    def _parse_findings(
        self,
        question: ResearchQuestion,
        rows: Any,
        url_by_index: dict[int, str],
        allowed_urls: set[str],
    ) -> list[ResearchFinding]:
        if not isinstance(rows, list):
            return []
        out: list[ResearchFinding] = []
        for row in rows:
            if not isinstance(row, dict) or not str(row.get("claim") or "").strip():
                continue
            citations = _citation_urls(
                row.get("citations") or row.get("evidence"),
                url_by_index,
                allowed_urls,
            )
            if not citations:
                continue
            stance = str(row.get("stance") or "neutral").lower()
            if stance not in VALID_STANCES:
                stance = EvidenceStance.NEUTRAL.value
            severity = str(row.get("severity") or "low").lower()
            if severity not in ("low", "medium", "high"):
                severity = "low"
            confidence = str(row.get("confidence") or "low").lower()
            if confidence not in ("low", "medium", "high"):
                confidence = "low"
            grades = [
                self._evidence[url].grade for url in citations if url in self._evidence
            ]
            category = str(row.get("category") or "other").strip().lower()
            out.append(
                ResearchFinding(
                    question_id=question.id,
                    topic=str(row.get("topic") or category or "general")[:80],
                    category=category if category in RISK_CATEGORIES else "other",
                    claim=str(row["claim"]).strip()[:600],
                    stance=EvidenceStance(stance),
                    severity=severity,
                    confidence=confidence,
                    citations=citations,
                    source_grade=_best_grade(grades),
                    corroborating_sources=len({_host(url) for url in citations}),
                )
            )
        return out

    def _parse_declared(
        self, rows: Any, url_by_index: dict[int, str], allowed_urls: set[str]
    ) -> list[ResearchContradiction]:
        if not isinstance(rows, list):
            return []
        out: list[ResearchContradiction] = []
        for row in rows:
            if not isinstance(row, dict) or not str(row.get("topic") or "").strip():
                continue
            citations = _citation_urls(row.get("citations"), url_by_index, allowed_urls)
            if len(citations) < 2:
                continue
            claims = [
                str(claim) for claim in (row.get("claims") or []) if str(claim).strip()
            ]
            out.append(
                ResearchContradiction(
                    topic=str(row["topic"])[:80],
                    claims=claims,
                    citations=citations,
                    severity=str(row.get("severity") or "medium").lower()
                    if str(row.get("severity") or "medium").lower()
                    in ("low", "medium", "high")
                    else "medium",
                )
            )
        return out

    def _set_unanswered(self, question: ResearchQuestion, reason: str) -> None:
        question.status = ResearchQuestionStatus.UNANSWERED
        question.confidence = "low"
        self._scope(question.id).gaps.append(reason)

    def _ranked_evidence(self, question: ResearchQuestion) -> list[WebEvidenceItem]:
        urls = self._question_urls.get(question.id, [])
        items = [self._evidence[url] for url in urls if url in self._evidence]
        items.sort(
            key=lambda item: (item.grade.quality_score, item.grade.match_score),
            reverse=True,
        )
        relevant = [item for item in items if item.grade.match_score >= MIN_MATCH_SCORE]
        return relevant or items

    def _scope(self, question_id: str) -> _QuestionScope:
        return self._scopes.setdefault(question_id, _QuestionScope([], [], []))

    def _aggregate(
        self, plan: ResearchPlan
    ) -> tuple[list[ResearchFinding], list[ResearchContradiction]]:
        findings: list[ResearchFinding] = []
        declared: list[ResearchContradiction] = []
        for question in plan.questions:
            scope = self._scope(question.id)
            findings.extend(scope.findings)
            declared.extend(scope.contradictions)
        contradictions = detect_contradictions(findings, self._evidence, declared)
        return _dedupe_findings(findings), contradictions

    def _expand_queries(self, plan: ResearchPlan, gaps: list[str]) -> bool:
        proposed = generate_followup_queries(plan, gaps, seed=self.seed, llm=self.llm)
        if proposed and self.llm is not None:
            self._llm_calls += 1
        changed = False
        for question in plan.questions:
            new_queries = proposed.get(question.id, [])
            existing = {query.lower() for query in question.queries}
            question_changed = False
            for query in new_queries:
                if query.lower() in existing:
                    continue
                if len(question.queries) >= self.budget.max_question_queries:
                    break
                question.queries.append(query)
                question_changed = True
                changed = True
            if question_changed and question.status != ResearchQuestionStatus.ANSWERED:
                question.status = ResearchQuestionStatus.OPEN
        return changed

    def _combine_gaps(
        self, plan: ResearchPlan, sufficiency_gaps: list[str]
    ) -> list[str]:
        gaps = list(sufficiency_gaps)
        for question in plan.questions:
            gaps.extend(self._scope(question.id).gaps)
        if self._degraded:
            gaps.append(
                "Research was degraded by a search/read/LLM failure; verify manually."
            )
        return _unique(gaps)[:20]

    def _summary(
        self,
        plan: ResearchPlan,
        findings: list[ResearchFinding],
        contradictions: list[ResearchContradiction],
        sufficiency_score: float,
    ) -> str:
        mandatory = [question for question in plan.questions if question.mandatory]
        answered = [
            question
            for question in mandatory
            if question.status
            in (ResearchQuestionStatus.ANSWERED, ResearchQuestionStatus.PARTIAL)
        ]
        risk_findings = [
            finding for finding in findings if finding.stance == EvidenceStance.RISK
        ]
        return (
            f"Researched {len(plan.questions)} questions ({len(answered)}/{len(mandatory)} "
            f"mandatory questions answered or partially answered) across "
            f"{self._queries_run} queries and {self._pages_read} page reads. "
            f"Found {len(risk_findings)} risk finding(s) and "
            f"{len(contradictions)} contradiction(s); sufficiency "
            f"{sufficiency_score:.0%}."
        )


_ANALYST_SYSTEM_PROMPT = (
    "You are a credit-research analyst. Answer the question using ONLY the numbered "
    "evidence supplied. Never invent facts, dates, amounts, or a credit rating. "
    "Distinguish an allegation from a confirmed finding; say so in the claim. Every "
    "finding must cite the URL of at least one numbered source. If the evidence does not "
    "answer the question, say that and mark status 'unanswered' or 'partial'. Output ONLY "
    "a JSON object with:\n"
    "{\n"
    '  "status": "answered"|"partial"|"unanswered",\n'
    '  "answer": str,\n'
    '  "confidence": "low"|"medium"|"high",\n'
    '  "citations": [url],\n'
    '  "findings": [{"topic": str, "category": str, "claim": str, '
    '"stance": "risk"|"positive"|"neutral", "severity": "low"|"medium"|"high", '
    '"confidence": "low"|"medium"|"high", "citations": [url]}],\n'
    '  "contradictions": [{"topic": str, "claims": [str], "citations": [url], '
    '"severity": "low"|"medium"|"high"}],\n'
    '  "gaps": [str]\n'
    "}\n"
    "Use category values such as fraud, litigation, regulatory, sanctions, default, "
    "distress, governance, accounting, insolvency, or other."
)


def _evidence_prompt(
    question: ResearchQuestion, evidence: list[WebEvidenceItem]
) -> str:
    lines = [
        f"Question id: {question.id}",
        f"Question: {question.text}",
        "",
        "Evidence:",
    ]
    for index, item in enumerate(evidence, start=1):
        lines.extend(
            [
                f"[{index}] {item.title or '(no title)'}",
                f"    url: {item.url}",
                f"    date: {item.published or 'unknown'} | source: {item.source}"
                f" | tier: {item.grade.tier} | grade: {item.grade.credibility}"
                f" | company-match: {item.grade.match_score:.2f}",
                f"    {(item.excerpt or item.snippet or '')[:1200]}",
            ]
        )
    return "\n".join(lines)


def _citation_urls(
    raw: Any, url_by_index: dict[int, str], allowed_urls: set[str]
) -> list[str]:
    if not isinstance(raw, list):
        return []
    urls: list[str] = []
    for value in raw:
        if isinstance(value, int) and value in url_by_index:
            urls.append(url_by_index[value])
            continue
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.isdigit() and int(stripped) in url_by_index:
                urls.append(url_by_index[int(stripped)])
                continue
            url = canonical_url(stripped)
            if url in allowed_urls:
                urls.append(url)
    return _unique(urls)


def _dedupe_findings(findings: list[ResearchFinding]) -> list[ResearchFinding]:
    seen: set[tuple[str, str]] = set()
    out: list[ResearchFinding] = []
    for finding in findings:
        key = (finding.question_id, finding.claim.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(finding)
    return out


def _dedupe_contradictions(
    contradictions: list[ResearchContradiction],
) -> list[ResearchContradiction]:
    seen: set[str] = set()
    out: list[ResearchContradiction] = []
    for contradiction in contradictions:
        key = contradiction.topic.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(contradiction)
    return out


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _best_grade(grades: list) -> str:
    order = {"high": 3, "medium": 2, "low": 1}
    if not grades:
        return "low"
    return max(
        (grade.credibility for grade in grades), key=lambda value: order.get(value, 0)
    )


def _host(url: str) -> str:
    try:
        from urllib.parse import urlparse

        return urlparse(url).hostname or url
    except ValueError:
        return url


def run_research(
    seed: CompanySeed,
    *,
    llm: Any | None = None,
    company: CompanyMetadata | None = None,
    line_items: list[LineItem] | None = None,
    notes: list[NoteItem] | None = None,
    facility: FacilityRequest | None = None,
    memory: CaseMemory | None = None,
    budget: ResearchBudget | None = None,
) -> ResearchReport:
    """Convenience wrapper for one full research run."""
    return ResearchAgent(
        seed,
        llm=llm,
        company=company,
        line_items=line_items,
        notes=notes,
        facility=facility,
        memory=memory,
        budget=budget,
    ).run()
