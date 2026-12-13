"""Deterministic source grading for public research evidence.

The model may read a page, but Python decides how much that page is worth: whether it is
a regulator or a blog, whether it is actually about this company, and how old it is.
Those scores are visible in the audit trail and feed the research sufficiency gate.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from ..schemas import CompanySeed, SourceGrade

TRACKING_QUERY_KEYS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "source",
}
LEGAL_SUFFIXES = {
    "ltd",
    "limited",
    "plc",
    "llc",
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "group",
    "holdings",
    "holding",
    "sa",
    "ag",
    "nv",
    "bv",
    "gmbh",
    "pte",
    "pvt",
    "private",
}
GENERIC_NAME_TOKENS = {
    "global",
    "international",
    "national",
    "general",
    "industries",
    "industrial",
    "services",
    "solutions",
    "systems",
    "technologies",
    "technology",
    "capital",
    "finance",
    "financial",
    "bank",
    "insurance",
    "energy",
    "resources",
    "enterprises",
}
RISK_TERMS = (
    "fraud",
    "investigation",
    "lawsuit",
    "litigation",
    "regulatory",
    "penalty",
    "fine",
    "sanction",
    "debarment",
    "insolvency",
    "bankruptcy",
    "administration",
    "restructuring",
    "default",
    "covenant",
    "forbearance",
    "going concern",
    "qualified opinion",
    "restatement",
    "auditor resignation",
    "resignation",
    "downgrade",
    "profit warning",
    "layoff",
    "closure",
)
GOVERNMENT_SUFFIXES = (
    ".gov",
    ".gov.uk",
    ".gov.in",
    ".gov.au",
    ".gc.ca",
    ".gob",
    ".mil",
)
PRIMARY_DOMAINS = {
    "sec.gov",
    "companieshouse.gov.uk",
    "fca.org.uk",
    "justice.gov",
    "ofac.treasury.gov",
    "europa.eu",
    "worldbank.org",
    "imf.org",
    "bis.org",
    "oecd.org",
    "sedar.com",
    "londonstockexchange.com",
    "asx.com.au",
    "hkexnews.hk",
    "sgx.com",
    "nseindia.com",
    "bseindia.com",
}
MAJOR_PRESS_DOMAINS = {
    "reuters.com",
    "bloomberg.com",
    "ft.com",
    "wsj.com",
    "apnews.com",
    "cnbc.com",
    "bbc.com",
    "bbc.co.uk",
    "nytimes.com",
    "theguardian.com",
    "economist.com",
    "nikkei.com",
    "scmp.com",
    "straitstimes.com",
    "economictimes.indiatimes.com",
    "livemint.com",
    "business-standard.com",
    "thehindu.com",
}
TIER_SCORES = {1: 1.0, 2: 0.8, 3: 0.55, 4: 0.3}
RECENCY_SCORES = {
    "fresh": 1.0,
    "recent": 0.8,
    "dated": 0.6,
    "old": 0.3,
    "unknown": 0.5,
}
EXCERPT_CHARS = 1200
READABLE_SNIPPET_CHARS = 160


def grade_source(
    seed: CompanySeed,
    *,
    title: str | None,
    url: str | None,
    snippet: str | None,
    published: str | None,
    excerpt: str | None = None,
    now: datetime | None = None,
) -> SourceGrade:
    """Grade one search result on provenance, company match, and recency."""
    host = _hostname(url)
    tier = _source_tier(host)
    text = " ".join(part for part in (title, snippet, excerpt) if part)
    match_score = company_match_score(seed, text, host)
    recency_score, _ = recency(published, now=now)
    readability = _readability_score(snippet, excerpt)
    is_primary = tier == 1 and (
        host.endswith(GOVERNMENT_SUFFIXES) or host in PRIMARY_DOMAINS
    )
    is_official = is_primary or _looks_like_company_site(seed, host)
    official_bonus = 0.1 if is_official else 0.0
    quality = round(
        0.40 * TIER_SCORES[tier]
        + 0.25 * match_score
        + 0.15 * recency_score
        + 0.10 * readability
        + official_bonus,
        4,
    )
    if quality >= 0.72 and match_score >= 0.45 and tier <= 2:
        credibility = "high"
    elif quality >= 0.48 and match_score >= 0.20:
        credibility = "medium"
    else:
        credibility = "low"
    return SourceGrade(
        tier=tier,
        credibility=credibility,
        match_score=round(match_score, 4),
        recency_score=round(recency_score, 4),
        quality_score=quality,
        is_primary=is_primary,
        is_official=is_official,
    )


def company_match_score(seed: CompanySeed, text: str, host: str = "") -> float:
    """Lexical company-match score in 0..1, with country/industry context bonuses."""
    lowered = f"{text} {host}".lower()
    names = [seed.company_name] + list(seed.aliases)
    name_tokens = _company_tokens(names)
    if not name_tokens:
        return 0.0
    matched_name = sum(1 for token in name_tokens if token in lowered)
    name_coverage = matched_name / len(name_tokens)
    context_tokens = _context_tokens(seed)
    context_hits = sum(1 for token in context_tokens if token in lowered)
    context_score = context_hits / len(context_tokens) if context_tokens else 0.0
    ticker_hit = 1.0 if seed.ticker and _ticker_present(seed.ticker, text) else 0.0
    return min(1.0, 0.75 * name_coverage + 0.15 * context_score + 0.10 * ticker_hit)


def recency(published: str | None, *, now: datetime | None = None) -> tuple[float, str]:
    """Map a published date to (score, band). Unknown dates are explicit, not fresh."""
    parsed = parse_published_date(published, now=now)
    if parsed is None:
        return RECENCY_SCORES["unknown"], "unknown"
    active_now = now or datetime.now(timezone.utc)
    age_days = max(0, (active_now - parsed).days)
    if age_days <= 90:
        return RECENCY_SCORES["fresh"], "fresh"
    if age_days <= 365:
        return RECENCY_SCORES["recent"], "recent"
    if age_days <= 730:
        return RECENCY_SCORES["dated"], "dated"
    return RECENCY_SCORES["old"], "old"


def parse_published_date(
    value: str | None, *, now: datetime | None = None
) -> datetime | None:
    """Parse common DDG/news date formats, including '3 days ago'."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    iso_candidate = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso_candidate)
        return _as_utc(parsed)
    except ValueError:
        pass
    try:
        return _as_utc(parsedate_to_datetime(text))
    except (TypeError, ValueError, OverflowError):
        pass
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        try:
            return datetime(
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
                tzinfo=timezone.utc,
            )
        except ValueError:
            return None
    relative = re.search(r"(\d+)\s+(day|week|month|year)s?\s+ago", text, re.IGNORECASE)
    if relative:
        active_now = now or datetime.now(timezone.utc)
        amount = int(relative.group(1))
        unit = relative.group(2).lower()
        days = {"day": 1, "week": 7, "month": 30, "year": 365}[unit] * amount
        return active_now - timedelta(days=days)
    return None


def select_excerpt(text: str, seed: CompanySeed, max_chars: int = EXCERPT_CHARS) -> str:
    """Keep the most relevant window of a page: company/risk terms first, else the top."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    terms = list(_company_tokens([seed.company_name] + list(seed.aliases))) + list(
        RISK_TERMS
    )
    positions = [
        lowered.find(term) for term in terms if term and lowered.find(term) >= 0
    ]
    if not positions:
        return cleaned[:max_chars]
    start = max(0, min(positions) - max_chars // 4)
    return cleaned[start : start + max_chars].strip()


def canonical_url(url: str | None) -> str:
    """Normalise a URL for dedup: drop fragment and tracking params, lowercase host."""
    if not url:
        return ""
    try:
        parsed = urlparse(url if "://" in url else f"https://{url}")
    except ValueError:
        return url.strip()
    if not parsed.netloc:
        return url.strip()
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in TRACKING_QUERY_KEYS
    ]
    path = parsed.path.rstrip("/") or "/"
    return urlunparse(
        (
            parsed.scheme.lower() or "https",
            parsed.netloc.lower(),
            path,
            "",
            urlencode(query),
            "",
        )
    )


def _source_tier(host: str) -> int:
    if not host:
        return 4
    if host.endswith(GOVERNMENT_SUFFIXES) or _matches_domain(host, PRIMARY_DOMAINS):
        return 1
    if _matches_domain(host, MAJOR_PRESS_DOMAINS):
        return 2
    if any(
        token in host for token in ("news", "business", "finance", "bank", "market")
    ):
        return 3
    return 4


def _matches_domain(host: str, domains: set[str]) -> bool:
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def _hostname(url: str | None) -> str:
    if not url:
        return ""
    try:
        host = (
            urlparse(url if "://" in url else f"https://{url}").hostname or ""
        ).lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _company_tokens(names: list[str]) -> set[str]:
    tokens: set[str] = set()
    for name in names:
        for raw in re.findall(r"[a-z0-9]+", (name or "").lower()):
            if len(raw) < 3 or raw in LEGAL_SUFFIXES:
                continue
            if raw in GENERIC_NAME_TOKENS and len(raw) < 7:
                continue
            tokens.add(raw)
    return tokens


def _context_tokens(seed: CompanySeed) -> set[str]:
    tokens: set[str] = set()
    for value in (seed.country, seed.industry):
        for raw in re.findall(r"[a-z0-9]+", (value or "").lower()):
            if len(raw) >= 4:
                tokens.add(raw)
    return tokens


def _ticker_present(ticker: str, text: str) -> bool:
    return bool(re.search(rf"\b{re.escape(ticker.lower())}\b", (text or "").lower()))


def _readability_score(snippet: str | None, excerpt: str | None) -> float:
    length = len(excerpt or "") or len(snippet or "")
    if length >= READABLE_SNIPPET_CHARS:
        return 1.0
    if length >= 50:
        return 0.6
    return 0.2


def _looks_like_company_site(seed: CompanySeed, host: str) -> bool:
    if not host or not seed.company_name:
        return False
    host_tokens = set(re.findall(r"[a-z0-9]+", host.replace("-", " ")))
    company_tokens = {
        token
        for token in _company_tokens([seed.company_name] + list(seed.aliases))
        if len(token) >= 5 and token not in GENERIC_NAME_TOKENS
    }
    return bool(host_tokens & company_tokens)


def _as_utc(value: datetime) -> datetime:
    return (
        value.replace(tzinfo=timezone.utc)
        if value.tzinfo is None
        else value.astimezone(timezone.utc)
    )
