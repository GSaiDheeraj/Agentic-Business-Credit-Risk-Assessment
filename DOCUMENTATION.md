# Credit Risk Assessment Agent — Complete Documentation

## What This Project Does (Plain English)

Imagine a company goes to a bank and says "We need a $10 million loan." Before the bank says yes or no, a credit officer must read the company's audited financial statements (often 3 years of annual reports as PDFs), compute dozens of financial ratios, compare those ratios against industry peers, look for any red flags in the news, and then write a formal **credit memo** explaining the decision.

This agent automates that entire process. You upload the PDFs, optionally provide a stock ticker and company name, and the agent returns:

- An **internal credit rating** (AAA through D, same scale as Moody's/S&P)
- A **lending decision** (approve / approve with conditions / refer to credit committee / decline)
- **Probability of Default (PD)** and **Loss Given Default (LGD)**
- A full **credit memo** explaining every number, checked by a deterministic critic
- A **question-driven research report** from public web/news (mandatory policy questions + case-specific questions), with source grades, allow-listed citations, contradictions, gaps and a sufficiency score
- An explicit **policy decision** describing what the agent may do autonomously and when a human must review

All decision-bearing numbers — ratios, benchmark position, score, grade, PD/LGD/EL, hard stops and lending decision — are computed in deterministic Python. Research and memo text are model-generated evidence/explanation, never the decision.

> **Document status.** Everything below describes the **current build** unless explicitly
> marked as target/planned. The current build is a **bounded agentic workflow**: extraction
> and research contain real tool-use loops, but orchestration is a fixed LangGraph state
> machine and several research/search/verification capabilities are still heuristic or
> one-shot.
>
> The target **pure-agentic** design — LLM-owned planning, iterative question generation,
> a rigorous search broker, claim-and-quote evidence verification, durable state, memory,
> safe actions, and trajectory evaluation — is in
> **[AGENTIC_UPGRADE.md](AGENTIC_UPGRADE.md)**. It is a roadmap, not an implemented feature.

---

## Full Architecture Flow

```mermaid
flowchart TD
    A[Upload PDFs\nAnnual Reports / Financials]
    B[Optional: Ticker Symbol\nyfinance fallback]
    C[Optional: Company Name\npublic-source research]
    D[doc_index.py\nPyMuPDF page extraction\n+ OpenAI embeddings index]
    E1[extract_company_metadata\nLLM Call 1]
    E2[extract_line_items\nLLM Call 2]
    E3[extract_notes\nLLM Call 3]
    E4[extract_facility_request\nLLM Call 4]
    F[marketdata.py\nyfinance free fallback\nfill missing cells]
    G[ratios.py\nDETERMINISTIC\n25+ ratios per period]
    H[benchmarks.py\nDETERMINISTIC\nsector quartile comparison]
    I[benchmarks.py\nDETERMINISTIC\ntrend direction + magnitude]
    J[LangGraph state machine\nplan → extract/enrich → research? → score]
    K[research/ agent\nmandatory + LLM questions\nsearch → read → grade → cite\ncontradictions → sufficiency loop]
    L[scoring.py\nDETERMINISTIC\n13-factor scorecard\nAAA-D rating + decision]
    M[narrative.py\nLLM memo + critic.py\nnumber/grade/decision checks]
    N[policy.py + actions.py\nDETERMINISTIC autonomy boundary]
    O[Streamlit UI / web UI\nrating + memo + research trace]

    A --> J
    B --> F
    C --> K
    J --> D
    D --> E1 & E2 & E3 & E4
    E1 & E2 & E3 & E4 --> F
    F --> G --> H --> I
    C --> J
    J --> K
    K --> L
    I & K --> L --> M --> N --> O
```

---

## Agentic Maturity: Current vs Target

The current build is best described as a **bounded agentic workflow**, not a pure agentic
system. The label is defensible for two parts only:

| Area | What is genuinely agentic today | What is still fixed / limited |
|---|---|---|
| Extraction | Four grounded extractors call `search_pages` / `get_page` themselves in a bounded tool loop (`tool_loop.py`) | Four fixed extractor roles; no document classifier/planner; no cross-statement tie-out or re-extraction on validation failure |
| Research | Plans mandatory + case-specific questions, searches, reads, grades, answers from evidence, detects contradictions, scores sufficiency, retries with new queries | Max 4 dynamic questions generated once; follow-up adds queries only, not questions; DuckDuckGo-only; URL-level citations; model-declared status |
| Orchestration | Conditional routing skips extraction/research when not applicable | Node order is hardcoded; `plan_node` checks booleans rather than planning; no LLM supervisor |
| Memory | Prior versions/reviews summarized into `CaseMemory` | No semantic retrieval, no learning from reviewer corrections, no source-reliability memory |
| Actions | Proposes follow-up actions | Actions are inert; no execution, approvals, or idempotency |
| State | LangGraph checkpoints + persisted snapshot | In-process `MemorySaver`; no durable cross-process resume or replay |
| Evaluation | Offline output regression | No trajectory, tool-choice, search-recall, or citation-precision evaluation |

The target architecture and phased roadmap are in **[AGENTIC_UPGRADE.md](AGENTIC_UPGRADE.md)**.
Its central rule:

> **The LLM owns the investigation — what to ask, where to look, what to read, what to
> verify, and when evidence is sufficient. Deterministic tools own the numbers, the rating,
> the limits, and the policy boundary.**

---

## Module-by-Module Deep Dive

### `doc_index.py` — PDF Ingestion + Semantic Search

**What it does:** Loads every PDF page using PyMuPDF, extracts raw text, and creates an embedding-based search index.

**Why embeddings?** Annual reports are 50–300 pages. The balance sheet is on pages 40–45, the cash-flow statement on pages 50–55, the notes on pages 70–120. Rather than sending all 300 pages to the LLM, the agent uses **semantic search**: it embeds a query like `"revenue EBITDA total debt"` and retrieves the 5–10 most relevant pages. This is called **Retrieval-Augmented Generation (RAG)**.

**Business analogy:** Before writing a report, an analyst reads the whole filing and bookmarks the relevant sections. The embedding index is that bookmark system.

```
Embedding = a list of ~1500 numbers that represents the "meaning" of a piece of text.
Two pieces of text with similar meaning produce similar numbers (high cosine similarity).
```

---

### `extraction.py` — Grounded LLM Extraction (4 LLM Calls)

This is where the LLM reads financial language and transcribes numbers — one of several model jobs, not the only one (research planning/analysis and memo writing also use the model).

#### How Data Gets Into Prompts

Each extractor is given the per-assessment page index through LangChain tools
(`search_pages`, `get_page`) and runs a bounded tool-calling loop (`tool_loop.py`). Python
does **not** pre-fetch a fixed top-k by one hardcoded query. The model decides which
searches to issue, which pages to read, and when it has enough evidence to emit the JSON
answer. That is what makes extraction a genuine tool-using loop rather than a single
retrieve-then-generate step.

Typical line-item exchange:

1. The model calls `search_pages("consolidated balance sheet statement of financial position", k=10)`.
2. It calls `search_pages("income statement profit and loss revenue EBITDA", k=10)` and
   `search_pages("statement of cash flows operating cash flow capex", k=10)`.
3. It may call `get_page(n)` for a specific page.
4. Once the evidence is sufficient it emits the JSON array.

**Example evidence returned by the tools:**

```
--- PAGE 42 (annual_report_2023.pdf) ---
CONSOLIDATED BALANCE SHEET
As at 31 December 2023  (USD millions)
                          2023    2022
Total assets             2,456   2,180
Current assets             890     760
Cash and equivalents       234     198
...

--- PAGE 47 (annual_report_2023.pdf) ---
INCOME STATEMENT
Revenue                  1,240   1,100
Operating expenses        (890)   (810)
EBIT                       350     290
...
```

**System prompt (instruction to the model):**

```
You are a financial-statement spreading analyst. Use the search_pages/get_page tools to
find the relevant pages, then transcribe every financial line item from the page text you
retrieve, for EVERY period (column) shown.
Rules:
1. Emit ONE record per (line item × period). If a row shows FY2023 and FY2022, emit two records.
2. Map each printed label to the single best standardised_label from the list.
   Common synonyms: Turnover/Net sales -> revenue; Borrowings -> short_term_debt or long_term_debt
3. Transcribe value EXACTLY as printed. Do NOT compute, sum, infer, or rescale.
4. Record unit as 'thousands' or 'millions' if stated, else 'absolute'.
5. Set statement_type to where the row appears.
Output ONLY a JSON array, no prose.
```

**LLM output (what comes back):**

```json
[
  {"label": "Revenue", "standardised_label": "revenue", "value": 1240, "currency": "USD",
   "unit": "millions", "period": "FY2023", "period_type": "annual",
   "statement_type": "income_statement", "page": 47},
  {"label": "Revenue", "standardised_label": "revenue", "value": 1100, "currency": "USD",
   "unit": "millions", "period": "FY2022", "period_type": "annual",
   "statement_type": "income_statement", "page": 47}
]
```

The LLM never adds numbers, never computes ratios, never makes judgements. It is purely a **reading and mapping machine**.

#### `StandardLabel` Vocabulary — Why It Matters

Every company calls things slightly differently:

- "Turnover" = "Net sales" = "Revenue" → all map to `StandardLabel.REVENUE`
- "Shareholders' funds" = "Net assets" = "Equity" → all map to `StandardLabel.TOTAL_EQUITY`
- "Borrowings" = "Bank debt" → map to `short_term_debt` or `long_term_debt` by maturity

This standardization is the **join key** that lets the deterministic ratio engine find the right numbers regardless of the company's specific vocabulary.

---

### `ratios.py` — Deterministic Ratio Engine (No LLM)

**What it does:** Takes the standardized line items and computes 18+ financial ratios per period. Same inputs → same ratios, always.

#### Unit Normalization

Before computing any ratio, all values are normalized to absolute units:

- "millions" × 1,000,000 → absolute
- "thousands" × 1,000 → absolute

So $1,240 millions becomes $1,240,000,000 — all ratios are computed on absolute numbers.

#### Derived Inputs

Some key inputs are constructed from parts:

```python
# EBITDA: prefer reported figure, else derive
EBITDA = EBIT + Depreciation & Amortization

# Total Debt: prefer reported total, else sum parts
Total Debt = Short-term Debt + Long-term Debt

# Net Debt: Total Debt minus Cash (how much debt would remain after using all cash)
Net Debt = Total Debt - Cash and Equivalents

# Free Cash Flow
FCF = Operating Cash Flow - Capital Expenditure
```

#### Every Ratio Computed

**Leverage Ratios** — How much debt does the company carry?

| Ratio                              | Formula                     | What it tells you                                                                                  |
| ---------------------------------- | --------------------------- | -------------------------------------------------------------------------------------------------- |
| **Debt/Equity**              | Total Debt ÷ Total Equity  | For every $1 of owner money, how much borrowed money exists?                                       |
| **Debt/Assets**              | Total Debt ÷ Total Assets  | What fraction of all assets is financed by debt?                                                   |
| **Net Debt/EBITDA**          | Net Debt ÷ EBITDA          | How many years of earnings would it take to pay off all debt? (2× = comfortable, 5× = stretched) |
| **Total Liabilities/Equity** | Total Liabilities ÷ Equity | Similar to D/E but includes trade payables and all obligations                                     |

**Liquidity Ratios** — Can the company pay bills in the next 12 months?

| Ratio                   | Formula                                              | Healthy range                                                           |
| ----------------------- | ---------------------------------------------------- | ----------------------------------------------------------------------- |
| **Current Ratio** | Current Assets ÷ Current Liabilities                | >1.5× is comfortable; <1.0× means current bills exceed current assets |
| **Quick Ratio**   | (Current Assets − Inventory) ÷ Current Liabilities | Excludes inventory since it can't always be sold quickly                |
| **Cash Ratio**    | Cash ÷ Current Liabilities                          | Most conservative: only counts actual cash                              |

**Profitability Ratios** — Is the business making money?

| Ratio                   | Formula                                       | What it tells you                                                                    |
| ----------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------ |
| **EBITDA Margin** | EBITDA ÷ Revenue                             | What % of every dollar of sales becomes operating cash profit before financing costs |
| **EBIT Margin**   | EBIT ÷ Revenue                               | Operating profit margin (before tax and interest)                                    |
| **Net Margin**    | Net Income ÷ Revenue                         | Bottom line: what % of sales stays as profit after everything                        |
| **ROE**           | Net Income ÷ Total Equity                    | Return on shareholders' investment                                                   |
| **ROA**           | Net Income ÷ Total Assets                    | How efficiently assets generate profit                                               |
| **ROCE**          | EBIT ÷ (Total Assets − Current Liabilities) | Return on Capital Employed: how efficiently long-term capital is deployed            |

**Coverage Ratios** — Can the company service its debt?

| Ratio                       | Formula                                     | Healthy range                                                                                     |
| --------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| **Interest Coverage** | EBITDA ÷ Interest Expense                  | 3× = safe; below 1.5× = distress signal (earnings barely cover interest)                        |
| **DSCR**              | (EBITDA − Capex) ÷ (Interest + Principal) | Debt Service Coverage Ratio: full debt payment coverage. <1.0× = can't pay debts from operations |
| **OCF/Total Debt**    | Operating Cash Flow ÷ Total Debt           | How many years of operating cash flow to repay all debt                                           |

**Cash Flow Quality Ratios**

| Ratio                     | Formula                   | What it tells you                                                                                   |
| ------------------------- | ------------------------- | --------------------------------------------------------------------------------------------------- |
| **Cash Conversion** | OCF ÷ Net Income         | Is reported profit turning into actual cash? >0.9 is healthy; <0.5 suggests earnings quality issues |
| **FCF Margin**      | (OCF − Capex) ÷ Revenue | Free cash flow as % of revenue: genuine cash available after maintaining/growing assets             |

**Efficiency Ratios**

| Ratio                    | Formula                         | What it tells you                                      |
| ------------------------ | ------------------------------- | ------------------------------------------------------ |
| **Asset Turnover** | Revenue ÷ Total Assets         | Revenue generated per dollar of assets                 |
| **Inventory Days** | (Inventory ÷ COGS) × 365      | How many days of sales sit in inventory                |
| **DSO**            | (Receivables ÷ Revenue) × 365 | Days Sales Outstanding: how long customers take to pay |

---

### `benchmarks.py` — Sector Benchmarking + Trend Analysis (No LLM)

#### Sector Benchmarking

**Business context:** A 15% EBITDA margin means different things in different industries. In supermarkets (thin margins), 5% is healthy. In software (fat margins), 15% is mediocre. The benchmark engine compares each ratio against sector quartiles stored in `reference.py`.

**Classification logic:**

```
above_75th → Strong performer (top quartile)
above_median → Above average
below_median → Below average
below_25th → Weak (bottom quartile) → triggers "material gap"
```

`higher_is_better` flips for leverage ratios: for Debt/Equity, being in the "bottom quartile" (very low leverage) is actually strong, not weak.

**Overall position:**

- **strong**: ≥60% of ratios in upper half AND no material gaps
- **weak**: ≥50% of ratios in lower half OR ≥2 material gaps
- **average**: everything else

#### Multi-Period Trend Analysis

For each key ratio (`net_debt_to_ebitda`, `interest_coverage`, `dscr`, `ebitda_margin`, `net_margin`, `current_ratio`, `ocf_to_total_debt`), the engine:

1. Takes the oldest-to-newest time series of values
2. Calculates percentage change from first to last period
3. Counts sign changes (volatility signal)

**Magnitude thresholds:**

- `< 10%` change → **minor**
- `10–25%` → **moderate**
- `> 25%` → **significant**

**Direction:**

- Increasing leverage → **deteriorating** (higher is worse)
- Increasing interest coverage → **improving** (higher is better)
- Volatile (multiple reversals) → **volatile**

**Management Commentary Signal (deterministic keyword scan):**
The agent reads the "Management Discussion & Analysis" text extracted from the PDF and counts risk words vs positive words:

Risk words: `"going concern", "loss", "decline", "impairment", "default", "covenant breach", "challenging", "shortfall"`

Positive words: `"growth", "record", "improved", "strong", "margin expansion", "outperform"`

Result is `"risk"`, `"neutral"`, or `"positive"` — no LLM needed.

---

### `research/` — Question-Driven Public-Source Research Agent

**Business context:** Audited financials tell you the past. The research agent covers the
rest: recent litigation, regulatory action, sanctions, distress, governance changes,
rating actions and management commentary. Unlike the previous fixed "six angles × two
queries" collector, it decides what to ask and can search again after seeing the evidence.

#### 1. Planning: mandatory policy questions + case-specific questions

`research/question_bank.json` is a versioned bank of **nine mandatory questions** owned by
policy, not by the model. It covers identity confirmation, recent developments, adverse
legal/regulatory events, sanctions/debarment, insolvency/default/distress, audit and
accounting integrity, management/ownership/governance, financial trajectory, and the
market/rating view.

`research/questions.py` loads that bank and asks the LLM for additional **case-specific**
questions derived from deterministic red flags (leverage, liquidity, negative equity,
going concern, audit opinion, etc.), prior-case memory and the extracted context. The model
cannot mark its own questions mandatory: `mandatory=True` exists only on bank rows. If the
planner fails, deterministic fallback questions are generated from the red flags. Query
templates are rendered from `CompanySeed` (`{company}`, `{country}`, `{industry}`,
`{ticker}`, `{year}`, `{lookback_year}`).

**Current limits (important for evaluating the “agentic” claim):**

- Dynamic question generation is **one-shot** and capped at **four** questions.
- The follow-up loop (`_expand_queries`) can add **queries** to existing questions, but it
  cannot add new **questions** from what the evidence revealed.
- Search is **DuckDuckGo-only** (`ddgs`) through `osint/search.py`; the research budget
  requests four results per query and two page reads per question, and pages are read as
  4,000-character HTML text only. There is no PDF/OCR/table reader, no primary-source
  adapter, and no query operators beyond what the LLM writes into the query string.
- Citations are **URL-level**. `_apply_analysis()` allow-lists URLs and trusts the model’s
  `status` if an allowed URL is cited; it does not verify that the cited page text supports
  the claim.
- There is no question critic, no entity-disambiguation pack, no search-result diversity
  constraint beyond one result per URL, and no per-domain rate limiting/caching across runs.

These are the gaps the pure-agentic research design in `AGENTIC_UPGRADE.md` closes:
iterative question portfolios, a question critic, a search broker with entity resolution and
primary-source adapters, a PDF/HTML/OCR reader, a claim-and-quote evidence graph, and
deterministic citation verification.

#### 2. Search → read → cite → grade → conflict → sufficiency

The loop in `research/agent.py` is deliberately bounded by `ResearchBudget` (defaults: two
iterations, two queries per question per pass, four search results per query, two page
reads per question, six total queries per question, four dynamic questions). Per pass:

1. Run planned web queries (plus news for general/financial/adverse/distress dimensions),
   deduplicated by canonical URL.
2. Read the highest-graded pages and extract a company-relevant excerpt
   (`research/grading.py:select_excerpt`).
3. Grade every source deterministically: tier 1 official/primary (government, regulator,
   exchange, company filing), tier 2 major press, tier 3 trade/other press, tier 4
   unknown; combined with company-match, recency and extract readability into
   `quality_score` and `credibility`.
4. Ask the model to answer the question using ONLY the numbered evidence. The model
   returns a status, answer, confidence, findings and any declared contradictions. Every
   citation is allow-listed against the actual evidence list; findings without a valid
   citation are discarded. Sources are linked back to the evidence record.
5. `research/contradictions.py` validates declared conflicts and also detects conflicts
   automatically: the same topic with both a `risk` and a `positive` finding and citations
   on both sides. A conflict is marked resolved when one side's best source is at least two
   tiers stronger; otherwise it stays unresolved and is disclosed to the memo, critic and
   policy engine.
6. `research/sufficiency.py` computes the stop rule from mandatory-question coverage,
   answer confidence, citation coverage, source quality and unresolved high-severity
   conflicts. If the score is below the threshold and budget remains, the agent asks the
   LLM for new queries (with a deterministic fallback) and goes around again.

The result is a full `ResearchReport`: questions and statuses, evidence with source grades,
findings with citations and corroboration counts, contradictions and resolutions, gaps,
query/page/LLM counts, degradation flags and timestamps. It is persisted inside the
assessment snapshot and exposed by `GET /assessments/{id}/research` and `/audit`.

#### 3. Scoring adapter

The deterministic scorecard already consumes the legacy `WebSentimentResult` contract.
`research/adapter.py` maps risk findings to `adverse_findings`, positive findings to
`positive_highlights`, and carries evidence/gaps/disambiguation confidence across. It does
**not** change a score; it only supplies richer evidence in the shape the scorer already
understands. The existing credibility discount in `scoring.py` still applies.

#### 4. Orchestration and policy

`orchestration/graph.py` is a **deterministic LangGraph state machine**. It is called a
“supervisor” in the code and docs because it orchestrates nodes, but it does **not** use an
LLM to choose the next node. The path is hardcoded except for two boolean skips:

```
plan → extract (if PDFs) → enrich (yfinance + memory)
     → research (if company known and enabled) → score
     → memo → critic → policy → persist → finalize
```

Conditional routing skips extraction when no PDFs are supplied and skips research when it
is disabled or the borrower cannot be identified. The graph uses `MemorySaver` and an
optional `interrupt_before=["finalize"]` for a true human-approval pause; the default API
flow uses the existing `POST .../review` boundary. Checkpoints are dropped after a normal
run and after a gated resume, so the in-memory store does not retain every case.

Making the next step model-driven — with typed tools, observations, reflection, re-planning
and durable state — is the central target of `AGENTIC_UPGRADE.md`. The current `plan_node`
only records booleans and chooses the first branch; it does not build or revise a plan.

`credit_risk/policy.py` evaluates the completed case against a versioned policy: hard
stops, decline decisions, non-investment-grade bands, material sector gaps, critic failure,
research sufficiency/degradation, unresolved high-severity contradictions, high-risk
research findings and missing facility data. It returns `requires_human`, reasons, allowed
actions and prohibited actions at autonomy level `L3_conditional`. `actions.py` turns those
into inert proposed actions (request documents, rerun research, resolve contradictions,
refer to committee); nothing is executed externally.

#### 5. Memory, critic and evaluation

- `memory.py` loads prior versions for the same borrower (grade, decision, key risks,
  research gaps, reviewer actions) into a compact `CaseMemory` used by the planner, memo
  and critic.
- `critic.py` deterministically checks the memo: grade and decision stated, every number
  traceable to a computed fact, hard stops acknowledged, high-severity research findings
  reflected, unresolved high-severity contradictions disclosed, research degradation
  disclosed. A failing memo is rewritten once and kept only if the score improves.
- `evaluation.py` is an offline regression harness: expected grade/decision, research
  sufficiency, citation coverage, contradiction count, critic pass and policy presence. It
  reads JSON case dumps and exits non-zero on failure, so it can run in CI.

---

### `scoring.py` — Deterministic Credit Scorecard

**This is the heart of the system.** No LLM — pure Python.

#### Factor Weights

```
LEVERAGE:               22 points max
DEBT_SERVICE_COVERAGE:  22 points max
LIQUIDITY:              16 points max
PROFITABILITY:          16 points max
CASH_FLOW_QUALITY:      14 points max
DETERIORATING_TREND:    16 points max
SECTOR_UNDERPERFORMANCE: 10 points max
SIZE_SCALE:              8 points max
JURISDICTION:            6 points max
AUDIT_QUALITY:          20 points max   ← biggest single factor
OFF_BALANCE_SHEET:      10 points max
ADVERSE_MEDIA:          14 points max   (web-sourced, lower weight)
MARKET_SENTIMENT:        8 points max   (web-sourced, lowest weight)
```

#### Severity Multipliers

```
"low"      → 0.0  (factor not present or acceptable)
"medium"   → 0.6  (factor present but not alarming)
"high"     → 1.0  (factor clearly adverse)
"critical" → 1.6  (near-default or hard stop)
```

**Example:** Leverage factor, weight=22, severity="high":

- Contribution = 22 × 1.0 = **22 points** added to risk score

#### Hard Stop

Two conditions immediately force the rating to **D / decline**, regardless of score:

1. **Adverse or Disclaimer audit opinion**: The auditor couldn't verify the accounts → non-reliance
2. **Going-concern note**: The auditor expressed doubt the company can survive the next 12 months

#### Score → Rating → Band → Decision

```
Score 0-20   → AAA/AA → Investment Grade Strong → "Reference + 80-130 bps"
Score 21-35  → A/BBB  → Investment Grade        → "Reference + 130-220 bps"
Score 36-50  → BB     → Sub-Investment Grade    → "Reference + 250-400 bps"
Score 51-65  → B/CCC  → Speculative             → "Reference + 450-700 bps"
Score 66-80  → CC/C   → Distressed              → "Bespoke / secured only"
Score 81+    → D      → Default                 → "n/a"
```

**Decision logic:**

```
DEFAULT band        → decline
DISTRESSED band     → decline
SPECULATIVE band    → refer to credit committee
SUB_INVESTMENT_GRADE or material benchmark gaps → approve with conditions
Otherwise           → approve
```

#### PD / LGD / Expected Loss

**Probability of Default (PD):** The statistical likelihood the borrower fails to repay within one year. Each rating grade carries a calibrated PD:

- AAA → 0.01% (near-zero)
- BBB → 0.25%
- BB  → 1.0%
- B   → 3.5%
- CCC → 12%
- D   → 100%

**Loss Given Default (LGD):** If the borrower defaults, what fraction of the loan is unrecoverable? Depends on collateral and industry. Typically 40–65%. E.g., `0.45` means you recover 55¢ per dollar lent.

**Expected Loss (EL) = PD × LGD:** The bank's average long-run credit loss per dollar lent. A BBB-rated loan: `0.0025 × 0.45 = 0.1125%` — the bank "charges" this into the loan pricing.

**Pricing suggestion:**

```
Investment Grade Strong → Reference Rate + 80-130 bps
```

"Reference rate" is the base rate (SOFR, LIBOR successor, etc.). "130 bps" means 1.30% added on top. So if the base rate is 5%, the loan charges 6.3%.

---

### `narrative.py` — Grounded Credit Memo (LLM Call 6)

The LLM writes the credit memo, but is given the **entire deterministic scorecard** and is told: do not recompute anything, do not change the grade, just explain what Python already decided.

**What goes into the prompt (compact scorecard):**

```json
{
  "company": "Acme Ltd",
  "industry": "Manufacturing",
  "rating_grade": "BB",
  "risk_band": "sub_investment_grade",
  "normalized_score": 44.2,
  "probability_of_default": 0.01,
  "loss_given_default": 0.45,
  "decision": "approve_with_conditions",
  "latest_ratios": {
    "net_debt_to_ebitda": 3.2,
    "interest_coverage": 4.1,
    "current_ratio": 1.8,
    "ebitda_margin": 0.14
  },
  "active_factors": [
    {"factor": "leverage", "severity": "high", "evidence": ["Net Debt/EBITDA = 3.2"]},
    {"factor": "deteriorating_trend", "severity": "medium", "evidence": ["trajectory: deteriorating"]}
  ],
  "sector_benchmark": {
    "overall_position": "average",
    "material_gaps": ["ocf_to_total_debt"]
  }
}
```

The LLM then writes: executive summary, financial analysis, key strengths, key risks, mitigants, recommended covenants, monitoring triggers — all grounded in the numbers above.

---

### `marketdata.py` — Yahoo Finance Fallback

If a PDF pack is incomplete (e.g., missing the cash-flow statement), and the user provides a stock ticker, the agent fetches that year's fundamentals from Yahoo Finance via `yfinance`. **Documents always win** — yfinance only fills gaps.

A discrepancy check flags when document and Yahoo Finance values differ by more than 2% (configurable via `YF_DISCREPANCY_TOL`). These mismatches often signal a units error in the PDF extraction.

---

## Data Flow Diagram — Prompts Detail

```mermaid
sequenceDiagram
    participant PDF as Annual Report PDFs
    participant IDX as Page Index (Embeddings)
    participant LLM as LLM (Claude/GPT)
    participant DET as Deterministic Engine
    participant DDG as DuckDuckGo Web

    PDF->>IDX: PyMuPDF extracts all pages
    IDX->>IDX: Embed each page text

    Note over IDX,LLM: LLM Call 1 — Company Metadata
    IDX->>LLM: Top 5 pages matching "company name auditor opinion"
    LLM->>DET: CompanyMetadata (name, industry, audit_opinion)

    Note over IDX,LLM: LLM Call 2 — Line Items
    IDX->>LLM: Top 10 pages matching "balance sheet revenue EBITDA"
    LLM->>DET: List[LineItem] one per (label × period)

    Note over IDX,LLM: LLM Call 3 — Notes
    IDX->>LLM: Top 6 pages matching "contingent liabilities going concern"
    LLM->>DET: List[NoteItem]

    Note over IDX,LLM: LLM Call 4 — Facility Request
    IDX->>LLM: Top 4 pages matching "credit facility loan requested"
    LLM->>DET: FacilityRequest

    DET->>DET: compute_ratios() → 18+ ratios per period
    DET->>DET: benchmark_ratios() → sector quartile position
    DET->>DET: analyse_trends() → direction + magnitude

    opt company known & research enabled
        DET->>DDG: mandatory + case-specific questions → web/news queries
        DDG->>DET: fetched pages + snippets
        DET->>DET: deterministic source grading + URL allow-listing
        Note over DDG,LLM: bounded per-question analysis calls
        DDG->>LLM: numbered evidence block for each question
        LLM->>DET: findings + citations + declared contradictions
        DET->>DET: contradiction policy + sufficiency gate (follow-ups if needed)
    end

    DET->>DET: score_case() → 13 factors → 0-100 score → AAA-D

    Note over DET,LLM: memo LLM call
    DET->>LLM: Compact scorecard + research facts
    LLM-->>LLM: Write grounded memo (no re-rating)
    DET->>DET: critic → policy boundary → persistence
```

---

## Business Terms Glossary

| Term                                  | Explanation                                                                                                                                                                                                                                               |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **EBITDA**                      | Earnings Before Interest, Taxes, Depreciation, and Amortization. Measures cash profit from operations before financing costs and accounting adjustments. Used because it's harder to manipulate than net profit and comparable across capital structures. |
| **Net Debt**                    | Total debt minus cash. If a company has $100M debt but $30M cash, net debt = $70M. The logic: they could use that cash to immediately pay down debt.                                                                                                      |
| **Interest Coverage**           | EBITDA ÷ Interest Expense. "How many times can earnings cover the interest bill?" 3× means earnings are 3× the interest payment — comfortable. Below 1.5× is distress.                                                                               |
| **DSCR**                        | Debt Service Coverage Ratio. Like interest coverage but includes principal repayments too. Shows whether the company can actually repay the loan from operations.                                                                                         |
| **Investment Grade**            | AAA through BBB. Banks, pension funds, and insurance companies can lend to / hold these without heavy capital charges.                                                                                                                                    |
| **Sub-Investment Grade**        | BB and below. Also called "junk" or "high-yield." Higher return required to compensate for higher default risk.                                                                                                                                           |
| **PD (Probability of Default)** | Statistical chance the borrower fails to make a scheduled payment within 12 months.                                                                                                                                                                       |
| **LGD (Loss Given Default)**    | If default happens, what fraction of the loan principal is unrecoverable? Depends on collateral. Unsecured loans have high LGD (~65%); secured by property have low LGD (~30%).                                                                           |
| **EL (Expected Loss)**          | PD × LGD. The "average" loss per dollar lent over many similar loans. Banks price this into the spread.                                                                                                                                                  |
| **Bps (Basis Points)**          | 1 bps = 0.01%. "100 bps over SOFR" means the loan charges the base rate + 1%.                                                                                                                                                                             |
| **Covenant**                    | A contractual condition attached to the loan. E.g., "Net Debt/EBITDA must stay below 4×." If breached, the bank can demand early repayment.                                                                                                              |
| **Going Concern**               | An auditor's warning that the company may not survive the next 12 months. This is an immediate hard stop — no rational bank lends to a company the auditor doubts will survive.                                                                          |
| **Adverse Audit Opinion**       | Auditor says the financial statements do NOT fairly represent the company's position. Worse than qualified.                                                                                                                                               |
| **PEP**                         | Politically Exposed Person. Senior government officials, their family members, and close associates. Higher money-laundering risk by definition.                                                                                                          |
| **Off-Balance-Sheet**           | Obligations that don't appear on the balance sheet itself but represent real risk. Example: guarantees given to subsidiaries, operating lease commitments, litigation outcomes.                                                                           |
| **Credit Memo**                 | A formal bank document that summarizes a credit decision, explains the rationale, states the terms, and records conditions/covenants. Required before any credit committee approves a loan.                                                               |

---

## High-Level Design (HLD) — Ideal Production Architecture

Everything in this section was written as a **target production redesign** before the API,
database, and orchestration layer existed. Many of those components are now implemented —
the FastAPI service, versioned Postgres persistence, pgvector index, parallel extraction,
the LangGraph state machine, and the research agent. The notes below call out what is still
target-only versus already built. The **pure-agentic control-plane upgrade** is a separate
target and is described in `AGENTIC_UPGRADE.md`; it is not part of the current build.

### Assumptions (illustrative — confirm with the business before committing engineering effort)

There is no production traffic to measure yet, so the numbers below are a starting
planning profile, not measured data:

- **Users.** An **internal enterprise tool** used by a bank's or NBFC's own credit /
  underwriting department — roughly **30–80 named internal analysts and credit-committee
  reviewers**, not an external or public-facing product.
- **Load.** **Tens to low hundreds of credit assessments per day**, concentrated in
  business hours — not per second, and not a public API under unpredictable load.
- **Payload size.** Each assessment ingests a **handful of PDF filings** (typically 1–5
  years of accounts), each **a few MB to tens of MB** — a submission pack rarely exceeds
  ~100 MB total.
- **Latency expectation.** Turnaround is **minutes, not sub-second** — each assessment
  makes multiple sequential grounded LLM calls (extraction, question-driven research,
  memo) plus embedding calls, so the honest user-facing expectation is "come back in a few minutes,"
  not a live request/response.
- **Compliance.** Strong audit/reproducibility requirements: **every rating decision must
  be reconstructable** — which document, which extracted figures, which prompt text,
  which model version, who ran it, and when (this mirrors NFR-3/NFR-4 and FR-8.1–8.3 in
  `REQUIREMENTS.md`; the API now persists version rows, the full assessment snapshot,
  research/policy/critic/action records and an agent trace in Postgres. Prompt-by-prompt
  text and token accounting are still not fully stored).

If actual measured volumes turn out to be materially different (e.g. thousands/day, or a
sub-second SLA), several choices below — the synchronous worker pool, the lack of a
message bus, the single Postgres instance — would need to be revisited.

### System context

```mermaid
flowchart LR
    analyst["Credit Analyst"]
    reviewer["Compliance Reviewer /\nCredit Committee"]

    subgraph SYS["Credit Risk Assessment System"]
        core["Assessment Service"]
    end

    llm["LLM API\n(grounded extraction, research analysis, memo, Q&A)"]
    mkt["Market Data Source\n(Yahoo Finance / yfinance)"]
    web["Public Web/News Search\n(DuckDuckGo)"]
    docs["Document Storage\n(uploaded filings, immutable)"]
    bench["Sector Benchmark & PD/LGD\nReference Data"]
    los["Loan Origination / Core Banking\n(optional, facility & borrower master data)"]

    analyst -->|upload filings, run assessment, ask Q&A| core
    reviewer -->|review, approve/correct, audit| core
    core -->|extraction / research / memo prompts| llm
    core -->|fill missing line items by ticker| mkt
    core -->|question-driven company research| web
    core -->|store/retrieve filing PDFs| docs
    core -->|resolve sector quartiles, PD, LGD| bench
    core -.->|optional: facility & case metadata| los
```

**Reasoning.** The two actors map directly to the two personas already named in
`REQUIREMENTS.md` (§4 Impact & End Users): the **credit analyst** who runs assessments and
the **compliance reviewer / credit committee** who reviews and signs off (FR-8.2). The four
external systems are exactly the ones the current code already talks to — an LLM API
(`config.get_llm()`), Yahoo Finance (`marketdata.py`), DuckDuckGo (`osint/search.py`) — plus
two that exist today only as bundled sample data and must become real external systems in
production: document storage (PDFs are currently written to a local temp file by
`app_streamlit/ui.py._to_temp` and never persisted) and a sector-benchmark / PD-LGD feed
(currently `reference.py`'s illustrative JSON, which the module's own docstring already
flags as swappable via `SECTOR_BENCHMARKS_PATH` / `RATING_PD_TABLE_PATH` /
`INDUSTRY_LGD_TABLE_PATH`).

### Component / container architecture

```mermaid
flowchart TB
    subgraph CLIENT["Presentation"]
        ui["Analyst Web UI\n(Streamlit is adequate at 30-80 users;\nreplace only if a richer workflow is needed)"]
    end

    subgraph API["API / Orchestration Layer"]
        gw["Assessment API\n(submit pack, poll status, ask Q&A)"]
        orch["Orchestrator\n= today's agent_graph.assess_pack /\nrun_credit_assessment"]
    end

    subgraph WORKERS["LLM-Bound Worker Pool (synchronous, bounded concurrency)"]
        ingest["Ingestion & Indexing\n= doc_index.py"]
        extract["Grounded Extraction\n= extraction.py (4 LLM calls)"]
        osint["Research Agent\n= research/ + osint/search.py"]
        mkt["Market-Data Fallback\n= marketdata.py"]
        memo["Memo, Critic & Q&A\n= narrative.py + critic.py + agent_graph.answer_question"]
    end

    subgraph DET["Deterministic Engine (in-process library, no I/O)"]
        ratios["ratios.py"]
        bench["benchmarks.py"]
        score["scoring.py"]
        ref["reference.py\n(versioned benchmark/PD/LGD tables)"]
    end

    subgraph STORE["Storage"]
        db["Audit / Assessment DB\n(Postgres)"]
        blob["Document Blob Store\n(uploaded PDFs, immutable)"]
        vec["Embedding Index\n(pgvector table, per-assessment)"]
    end

    subgraph EXT["External"]
        llmapi["LLM API Gateway"]
        yf["yfinance / Yahoo Finance"]
        ddg["DuckDuckGo"]
        secrets["Secrets Manager\n(LLM_API_KEY, EMBED_LLM_API_KEY)"]
    end

    ui --> gw --> orch
    orch --> ingest --> vec
    orch --> extract --> llmapi
    orch --> mkt --> yf
    orch --> osint --> ddg
    osint --> llmapi
    orch --> ratios --> bench --> score
    score --> ref
    orch --> memo --> llmapi
    orch --> db
    ingest --> blob
    extract -. reads secrets .-> secrets
    memo -. reads secrets .-> secrets
```

**Mapping to the real modules.** Nothing in this diagram is invented: `doc_index.py`
already is the ingestion/indexing component (`PageIndex`), `extraction.py` already is the
grounded-extraction component, `marketdata.py` and `osint/search.py` are isolated adapters
to the free external data sources, `research/` is the question-driven research agent,
`ratios.py` / `benchmarks.py` / `scoring.py` are pure functions with no I/O (the
"Deterministic Engine" box is literally these modules), and `narrative.py` +
`critic.py` + `agent_graph.answer_question` are the LLM-generated text call sites. The
API/orchestration layer (`orchestration/` + FastAPI), versioned persistence, and the
pgvector index are now real; durable object storage, a managed secrets vault, and a
production queue are still target-only.

### Concurrency model

**Recommendation: stay synchronous, with a small bounded worker pool — no framework-wide
async rewrite, and a queue only for durability, not throughput.**

- **Where the time actually goes.** The workflow makes up to **4 parallel extraction
  LLM calls** (`extract_company_metadata`, `extract_line_items`, `extract_notes`,
  `extract_facility_request`), **1 embedding batch call** to index every page
  (`PageIndex.__init__` → `embedder.embed_documents`) plus **1 embedding call per
  extractor query** (`PageIndex.search` → `embedder.embed_query`), a **variable number of
  research calls** (one planning call, one analysis call per researched question, and up
  to one follow-up-query call), a memo call, and at most one critic rewrite call. Ratios,
  benchmarks and scoring run in milliseconds; they are not the bottleneck and gain
  nothing from concurrency.
- **Why not async end-to-end.** Rewriting the LangChain call sites
  (`config.get_llm().invoke(...)`) and the `yfinance`/`ddgs` calls to `asyncio` would only
  pay off if the service needed to hold many hundreds of requests in flight
  simultaneously waiting on I/O. At "tens to low hundreds of assessments per day," peak
  concurrent in-flight assessments is realistically single digits. An async rewrite adds
  an event loop, async-safe client variants, and a harder debugging model for zero
  measurable throughput gain here — it is complexity added on spec, not in response to a
  real bottleneck. Reject.
- **Why a bounded thread pool inside one assessment.** The 4 extraction calls in
  `pipeline.extract_documents` all read the **same already-built `PageIndex`** and are
  independent of each other's output (`company`, `line_items`, `notes`, `facility` do not
  feed into one another). Because each call is I/O-bound (blocked on the LLM API, not on
  CPU), they run through a `ThreadPoolExecutor(max_workers=4)` and are collected with
  `as_completed`, mapping each future back to which extractor it came from. That is already
  implemented, not just proposed.
- **Why a lightweight queue, and why not skip it.** A single assessment takes minutes.
  Holding an HTTP request open for minutes risks load-balancer/browser timeouts and loses
  the whole job if a worker process restarts mid-run (a deploy, an OOM, a crash). The
  current API already decouples accept-from-execute with `FastAPI BackgroundTasks` and a
  `created` row; that is enough for one process, but not durable across a restart. At
  production scale, replace it with a small durable queue (**AWS SQS** if on AWS, or
  **Celery with a Redis/RabbitMQ broker** if on-prem — pick whichever this bank's infra
  team already operates), and a small fixed pool of **4–8 worker processes** each runs the
  workflow synchronously. The queue buys **durability and decoupled timing**, not
  horizontal scale.

### Data / persistence design

**What needs a database:** everything that must be reproducible and auditable later —
the assessment record itself, the extracted line items, the computed ratios, the
scorecard's factor-by-factor breakdown, the generated memo, the research report,
the reconciliation notes, and — critically for NFR-4/regulatory explainability — **which
model version, which prompt version, which reference-data version, and which analyst**
produced each of those. None of this is persisted today; `CreditAssessment` (already a
fully-nested Pydantic tree in `schemas.py`, `agent_graph.run_credit_assessment`'s
`metrics` dict, e.g. `llm_calls`, `latency_ms`) exists only for the lifetime of one
Streamlit run or one CLI invocation.

**What stays stateless / in-memory:** the deterministic computation itself. `ratios.py`,
`benchmarks.py` and `scoring.py` are pure functions of their inputs with no I/O — they
should remain an in-process library call, not a service, since there is nothing to scale
or persist about the computation step (only its *inputs and outputs* need to be
persisted). The per-assessment `PageIndex` embeddings are also disposable at read time —
they're cheap to regenerate from the stored PDF, so only the source PDF (in blob storage)
is the thing that must never be lost; the embeddings are a derived cache.

**Proposed schema shape (entities, not DDL):**

| Table                                | Purpose                                                | Key columns                                                                                                                                                                                                                                                                                                |
| ------------------------------------ | ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `assessments`                      | one row per run — the audit anchor                    | `id`, `company_id`, `ticker`, `requested_by`, `requested_at`, `status`, `model_name`, `model_version`, `prompt_version`, `reference_data_version`, `llm_call_count`, `latency_ms`, `grade`, `band`, `decision`, `pd`, `lgd`, `expected_loss_pct`, `hard_stop_reason` |
| `assessment_documents`             | which PDFs fed the run                                 | `assessment_id`, `filename`, `storage_uri`, `sha256_hash`, `page_count`                                                                                                                                                                                                                          |
| `line_items`                       | extracted figures (`schemas.LineItem`)               | `assessment_id`, `label`, `standardised_label`, `value`, `currency`, `unit`, `period`, `statement_type`, `page`, `source` (`doc` \| `yfinance:<ticker>`)                                                                                                                           |
| `ratios`                           | computed ratios (`schemas.RatioValue`)               | `assessment_id`, `period`, `ratio_name`, `value`, `category`, `missing_inputs` (jsonb), `pages` (jsonb)                                                                                                                                                                                      |
| `benchmark_comparisons`            | (`schemas.BenchmarkComparison`)                      | `assessment_id`, `ratio_name`, `company_value`, `sector_p25/median/p75`, `classification`, `is_material_gap`                                                                                                                                                                                   |
| `rating_factors`                   | scorecard breakdown (`schemas.RatingFactorResult`)   | `assessment_id`, `factor_type`, `severity`, `weight`, `contribution`, `evidence` (jsonb)                                                                                                                                                                                                       |
| `credit_memos`                     | (`schemas.CreditMemo`), 1:1 with `assessments`     | `assessment_id`, `executive_summary`, `financial_analysis`, `key_strengths/risks/mitigants/covenants/triggers` (jsonb)                                                                                                                                                                             |
| `web_sentiment` / `web_evidence` | (`schemas.WebSentimentResult` / `WebEvidenceItem`) | `assessment_id`, `overall_sentiment`, `disambiguation_confidence`, findings & evidence (jsonb)                                                                                                                                                                                                       |
| `reconciliations`                  | (`schemas.DataReconciliation`)                       | `assessment_id`, `discrepancies`, `ratio_gaps`, `filled` (jsonb)                                                                                                                                                                                                                                   |
| `reviews`                          | human-in-the-loop sign-off (FR-8.2)                    | `assessment_id`, `reviewer_id`, `action` (`approved`\|`corrected`\|`rejected`), `corrected_fields` (jsonb), `reviewed_at`                                                                                                                                                                  |
| `reference_data_versions`          | which benchmark/PD/LGD snapshot was live               | `version_id`, `effective_from`, `sector_benchmarks` / `pd_table` / `lgd_table` (jsonb) — an `assessments.reference_data_version` foreign key pins each run to an immutable snapshot                                                                                                           |

**SQL vs NoSQL — and why SQL wins here.** The access pattern is (1) **write-once,
essentially immutable audit records** — one write per assessment, never updated except by
an explicit, separately-logged human review; (2) **read-by-assessment-id** — a single
analyst or reviewer pulling up one case; and (3) **occasional cross-assessment
aggregation** — "how many BB-and-below ratings this quarter," portfolio-level ICAAP/Basel
reporting (REQUIREMENTS §4, §5.1). That is a relational-shaped, well-understood, joinable
schema with a real reporting need, which is exactly what a SQL database (Postgres) is
built for; the nested bits that don't fit neatly into columns (`evidence`,
`missing_inputs`, memo lists) fit fine as `jsonb` columns without giving up the relational
core. **Reject a pure document store (e.g. MongoDB):** `CreditAssessment` genuinely *is*
document-shaped (it's already one nested Pydantic tree, and `model_dump()` would produce
a natural per-assessment document), so a document store is not a bad fit — but it makes
the regulatory aggregation queries and the human-review joins (matching a corrected line
item back to the ratio and factor it affected) more awkward, and at tens/day write volume
none of a document store's horizontal-write-scaling advantages apply. **Pragmatic
middle path:** keep the normalized tables above for anything that needs to be filtered,
joined or aggregated, and *additionally* store the full `CreditAssessment.model_dump()`
as one `jsonb` audit blob on the `assessments` row — an exact, cheap-to-produce
"as-computed" snapshot that sidesteps any risk of the normalized tables drifting from
what the Pydantic model actually produced.

### Deployment topology

```mermaid
flowchart TB
    subgraph INTERNET["Public internet"]
        llmapi["LLM API Gateway"]
        yf["Yahoo Finance"]
        ddg["DuckDuckGo"]
    end

    subgraph VPC["Bank VPC / on-prem network"]
        lb["Load Balancer"]
        subgraph APPTIER["Application tier"]
            api["Assessment API\n(N replicas)"]
            queue["Task Queue\n(SQS / Redis+Celery)"]
            worker["Assessment Workers\n(4-8 processes,\nrun assess_pack synchronously)"]
        end
        pg["Postgres\n(assessments, ratios, factors,\nmemos, pgvector embeddings)"]
        blob["Object Storage\n(uploaded PDFs, immutable)"]
        vault["Secrets Manager / Vault\n(LLM_API_KEY, EMBED_LLM_API_KEY)"]
        proxy["Egress Proxy\n(only path out of the VPC)"]
    end

    analyst["Analyst Browser"] --> lb --> api
    api --> queue --> worker
    worker --> pg
    worker --> blob
    api --> pg
    worker -->|reads short-lived creds| vault
    worker --> proxy --> llmapi
    worker --> proxy --> yf
    worker --> proxy --> ddg
```

**Reasoning.** REQUIREMENTS.md's NFR-5 explicitly calls for VPC-/on-prem-first
deployment and "no sensitive financial data leaving the customer boundary," so every
outbound call — to the LLM gateway, to Yahoo Finance, to DuckDuckGo — is routed through a
single egress proxy that can be monitored, allow-listed and, if compliance requires it,
switched off per data source (the code already supports this at the feature level:
`enable_web_sentiment` and the optional `ticker` are both already off-by-default-safe
toggles in `agent_graph.assess_pack`). The embedding index is kept in **Postgres with the
`pgvector` extension** rather than a standalone vector database (Pinecone/Weaviate/etc.):
each assessment embeds only a handful of PDF pages (`doc_index.PageIndex` embeds all pages
of a pack in one batch call), the corpus per assessment is tiny, and there is no
cross-assessment semantic search requirement — introducing a second specialized data store
for a workload this small would be unjustified operational overhead. Secrets
(`LLM_API_KEY`, `EMBED_LLM_API_KEY` in `config.py`) move out of the `.env` file the POC
reads today and into the bank's secrets manager, injected as short-lived credentials into
the worker containers only.

### Security & compliance

- **PII / financial-data handling.** Filings contain confidential business data
  (registration numbers, employee counts, management names in `CompanyMetadata`) and, via
  the OSINT step, the company's public identity is sent to a third-party search engine —
  that is a real data-boundary decision, not a technicality, and should be an explicit,
  auditable, compliance-approved toggle (the code already makes it a toggle —
  `enable_web_sentiment` — but production needs that decision logged per run, not just
  possible). Encrypt at rest (Postgres, object storage) and in transit (TLS to the LLM
  gateway and to `yfinance`/DuckDuckGo).
- **Access control (RBAC).** At minimum the two roles already implied by
  REQUIREMENTS §4: **Credit Analyst** (create/run assessments, view own cases, submit
  corrections) and **Compliance Reviewer / Credit Committee** (view all cases,
  approve/reject, cannot silently edit extracted figures — matches FR-8.2's "review,
  correct and approve" with the correction itself being a separately logged, attributed
  action). Enforce this in the API layer against the bank's SSO/OIDC identity, not in the
  UI — the current Streamlit POC has no auth at all.
- **Audit logging & model/prompt versioning.** Persist, per assessment: `LLM_MODEL_NAME`
  (from `config.py`), a version tag for each system prompt used (the prompts embedded in
  `extraction.py`, `narrative.py`, `research/` and `agent_graph.answer_question` are
  currently plain string literals with no version identifier), the research question-bank
  version (`bank_version`), and which `reference.py` snapshot (sector benchmarks / PD
  table / LGD table) was active. This is what actually makes a rating "reconstructable"
  per this section's own assumption — reproducing the deterministic math from stored line
  items is not enough if the prompt, policy, or benchmark table has since changed
  underneath it.

### Observability

`logconf.py` already establishes the right pattern — a single named logger
(`credit_risk`) writing structured, human-readable lines to stderr and optionally to a
file — production should extend this pattern, not replace it, adding an `assessment_id`
correlation field to every line so a single run's events can be pulled together.

- **Ingestion (`doc_index.py`):** log page count and index-build latency at the
  ingestion boundary (currently `agent_graph._log.info` logs the extracted line-item
  count but not how long `PageIndex.__init__`'s embedding call took).
- **Every LLM call (the 4 extractors, research planning/analysis/follow-ups, the memo,
  critic rewrite, Q&A answer):** this is the single highest-value gap — `extraction.py`,
  `narrative.py`, `research/agent.py` and `research/questions.py` call
  `get_llm().invoke(...)` directly today with **no latency or token/cost capture at all**.
  Wrap the shared `config.get_llm()` call site with a LangChain callback that records
  latency, token counts, and — if the gateway exposes pricing — a computed cost, tagged
  with `assessment_id` and which agent fired it. The per-run `metrics["llm_calls"]` counts
  chat completions but not the embedding calls `PageIndex` makes (1 batch call + 1 per
  extractor query) — those cost money too and belong in the same metric.
  Cost and latency here matter because this is where essentially all of an assessment's
  wall-clock time and dollar cost lives; the deterministic stages are free by comparison.
- **Deterministic engine (`ratios.py`, `benchmarks.py`, `scoring.py`):** these are
  pure, millisecond-scale transforms — log one completion event per stage (already done
  via `agent_graph`'s reasoning trace), not a line per ratio; per the repo's own
  observability convention, instrumentation belongs at I/O boundaries and unit-of-work
  entry points, not inside pure helpers.
- **External data adapters (`marketdata.py`, `osint/search.py`, `research/agent.py`):** already log
  meaningfully (`_log.warning` on discrepancies, `dbg()` trace lines in `osint/search.py`,
  research degradation/follow-up warnings) — the one fix needed is that `osint/search.py`'s
  `dbg()` writes straight to `stderr` independently of `logconf.get_logger()`, so its
  verbosity and destination can't be controlled by
  `CREDIT_RISK_LOG_LEVEL`/`CREDIT_RISK_LOG_FILE` the way everything else is; route it
  through the same logger.
- **Extraction confidence.** No extractor returns a self-reported confidence score today
  (nor should it ask the LLM to — self-reported LLM confidence is unreliable). A more
  trustworthy, already-available proxy is **extraction completeness**: `ratios.py`'s
  `RatioValue.missing_inputs` and `pipeline.ratio_gaps` already compute exactly which
  standardised labels were absent — surface that as a per-assessment "% of expected line
  items found" metric instead of inventing a new LLM-derived confidence number.

---

## Pure-Agentic Upgrade (Target Design — Not Yet Built)

> This section is a **target design**, not a description of the current code. The full
> blueprint, gap analysis, and phased roadmap are in
> **[AGENTIC_UPGRADE.md](AGENTIC_UPGRADE.md)**.

The target is an **LLM-owned investigation layer** over the existing deterministic credit
engine:

```mermaid
flowchart TD
    T[Trigger: upload / schedule / alert] --> S[Supervisor<br/>LLM planner and router]
    S --> P[Typed plan and task graph]
    P --> E[Executor loop<br/>choose tool → observe → reflect → re-plan]

    E --> D[Document agent]
    E --> R[Research agent]
    E --> A[Analysis agent]
    E --> M[Memory agent]
    E --> H[Human / action agent]

    D --> C[Deterministic compute plane<br/>ratios · benchmarks · scorecard · PD/LGD · limits]
    R --> C
    A --> C
    M --> C

    C --> W[Memo writer]
    W --> K[Critic and verifier]
    K --> G[Policy and human gate]
    G --> O[Persist · replay · evaluate]
```

The control plane is agentic. The compute plane is deterministic. The policy plane is
non-negotiable.

### What changes

| Layer | Target change |
|---|---|
| **Supervisor** | Replace fixed edges with an LLM planner/router that builds a typed plan, chooses tools, observes results, reflects, and re-plans within a budget |
| **Tools** | Typed registry with JSON schemas, permissions, side-effect classes, timeouts, retries, rate limits, cost, and idempotency |
| **Documents** | Document agent classifies filings, plans extraction, validates balance-sheet/cash-flow tie-outs, re-reads, uses OCR/tables, and requests missing documents |
| **Questions** | Iterative question planner: mandatory bank stays policy-owned; LLM adds/retires case questions with a question critic, priorities, decision-factor links, and acceptance criteria |
| **Search** | Search broker: structured query compiler, entity resolution/namesake guard, DuckDuckGo as one backend, primary-source adapters, result triage, diversity constraints, search critic, caching |
| **Evidence** | Claim-and-quote graph: every claim has quote spans checked against fetched text; citations verified; contradictions at claim level; sufficiency from verified evidence |
| **Analysis** | Deterministic analysis tools the agent chooses from: covenant headroom, maturity wall, liquidity runway, stress cases, peer comps, FX, related parties, collateral |
| **Memory** | Working / episodic / semantic / procedural memory; reviewer corrections and source reliability written back |
| **Actions** | Permissioned safe actions (request docs, create task, notify, schedule, committee pack) with approvals, idempotency, audit; no disbursement/approval/limit change |
| **State** | Postgres checkpointer, event log, replay, crash recovery, idempotent version creation |
| **Observability** | Per-tool/per-LLM spans, tokens, cost, latency, retries, query/result/page traces |
| **Evaluation** | Trajectory and tool-use assertions, search recall, citation precision, entity-disambiguation precision, human override rate, fault injection |
| **Security** | Prompt-injection sanitization, SSRF protection, RBAC, PII redaction, prompt/model/tool versioning, kill switch and budgets |
| **Operation** | Event-driven re-assessment (new filing, news, sanctions, covenant date, annual review) and a portfolio watchlist |

### Question planner v2

The mandatory bank remains policy-owned and versioned. The model can add case-specific
questions but cannot delete or downgrade mandatory ones. Questions are refreshed after
document extraction, the first search pass, a contradiction, a sufficiency gap, a new
document, human feedback, and a prior-case comparison.

Each question carries: rationale, decision factor, expected evidence/source type, search
strategy, acceptance criteria, parent/child relationship, priority, weight, and a status
lifecycle (`open → in_progress → answered / partial / unanswerable / superseded`).

A deterministic **question critic** checks materiality, answerability, duplication, entity
specificity, non-leading phrasing, source feasibility, and coverage. “Unknown unknown” and
falsification prompts are added explicitly:

- “What would a skeptical credit committee ask that we have not asked?”
- “What evidence would falsify the current risk view?”
- “What changed since the last assessment?”
- “What is the repayment source, and what could break it?”
- “Who are the UBOs, and are any PEPs or sanctioned?”
- “What is customer/supplier concentration?”
- “Which covenants would fail under a 20% revenue decline?”

### Search broker

DuckDuckGo becomes one backend, not the architecture. The broker compiles structured
queries (entity, event, source type, jurisdiction, language, time range, operators,
negative namesake terms), resolves the entity first (legal name, aliases, registration
number, LEI, ticker, directors, UBOs, addresses), and federates:

- company registries (Companies House, MCA, SEC EDGAR, ASIC, …)
- exchange filings (NSE/BSE, LSE, HKEX, SGX, …)
- regulators, courts, insolvency registers
- sanctions/PEP lists (OFAC, EU, UN, World Bank debarment)
- GLEIF for LEI/group structure
- rating agencies, credit news, local-language press

Results are triaged for entity match, source tier, recency, relevance, novelty, language,
and snippet quality; page selection enforces source diversity and deduplication. A search
critic detects zero results, low entity match, source monoculture, missing primary sources,
stale results, or an unanswered question, then reformulates, translates, switches source,
follows a citation, or declares the question unanswerable.

### Evidence and verification

The current research loop allow-lists URLs and trusts the model’s status if a URL is cited.
The target evidence graph requires:

- every claim to have one or more quote spans
- every quote to be checked against the fetched page text
- citations to match entity, date, and claim
- unsupported claims to be rejected or downgraded
- contradictions to be detected at claim level
- sufficiency to be computed from verified evidence, not model self-report

This is the difference between “grounded-looking” and genuinely grounded.

### Roadmap

| Phase | Scope | Exit criterion |
|---|---|---|
| **0 — Foundations** | Tool registry, typed plan/state, durable checkpointer, tracing, budgets, fake-tool harness | Every tool call audited; killed run can resume |
| **1 — Research & search** | Iterative question planner, search broker, reader, evidence graph, citation verifier, research critic | Finds known adverse events on a golden set; no claim without a verified quote |
| **2 — Documents & analysis** | Document agent, extraction verifier, OCR/table fallback, reconciliation, analysis tools | Extraction self-validates; agent chooses case-relevant analyses |
| **3 — Supervisor, memory, actions** | LLM supervisor with re-planning, memory v2, safe action executor, human-in-the-loop tools | No fixed sequence; safe actions execute with audit |
| **4 — Continuous & production** | Event triggers, watchlist, agent console, streaming API, RBAC, fault injection | Proactive, resilient, trajectory-evaluated operation |

### What stays deterministic

Ratios, benchmarking, trend classification, scorecard weights, grade, band, PD/LGD/EL,
lending decision, hard stops, risk limits, policy, source tiering, citation allow-listing,
contradiction policy, sufficiency scoring, audit, permissions, and approval authority.
The LLM never computes a decision-bearing number and never overrides the grade.

---

## Low-Level Design (LLD)

This section is structural — module responsibilities, schemas, function signatures, and
the actual call order — as a complement to the prose in "Module-by-Module Deep Dive"
above, grounded directly in the code in `credit_risk/` and `app_streamlit/ui.py`.

### Per-module responsibility table

| Module                  | Responsibility                                                                                            | Key functions / classes exported                                                                                                                                                                                                                                                                             |
| ----------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `config.py`           | LLM + embedding client configuration from environment variables                             | `get_llm()`, `get_embedder()`                                                                                                                                                                                                                                                                  |
| `logconf.py`          | Single named (`credit_risk`) logger to stderr + optional file                                           | `get_logger()`                                                                                                                                                                                                                                                                                             |
| `schemas.py`          | Pydantic models/enums for every extraction, research, policy and deterministic record in the pipeline  | `LineItem`, `CompanyMetadata`, `NoteItem`, `FacilityRequest`, `RatioValue`, `FinancialRatios`, `SectorBenchmarkResult`, `TrendAnalysis`, `RatingFactorResult`, `CreditScorecard`, `CreditMemo`, `WebSentimentResult`, `ResearchPlan`, `ResearchQuestion`, `ResearchFinding`, `ResearchContradiction`, `ResearchReport`, `SourceGrade`, `CaseMemory`, `Critique`, `PolicyDecision`, `AgentStep`, `AgentAction`, `DataReconciliation`, `CreditAssessment` (full list below) |
| `doc_index.py`        | PDF → per-page text chunks; in-memory cosine-similarity embedding index                                  | `PageChunk`, `load_pdf_as_pages()`, `load_pack_as_pages()`, `PageIndex` (`.search()`, `.get_page()`)                                                                                                                                                                                             |
| `tools.py`            | LangChain`@tool` wrappers exposing the page index to an agent-style caller                              | `set_page_index()`, `search_pages`, `get_page`, `TOOLS` / `TOOL_MAP`                                                                                                                                                                                                                               |
| `extraction.py`       | Grounded LLM extraction of company metadata, line items, notes, facility request                          | `extract_company_metadata()`, `extract_line_items()`, `extract_notes()`, `extract_facility_request()`                                                                                                                                                                                                |
| `marketdata.py`       | Deterministic Yahoo Finance fallback — fetch + map to`StandardLabel`, fill document gaps               | `yfinance_available()`, `fetch_fundamentals()`                                                                                                                                                                                                                                                           |
| `ratios.py`           | Deterministic ratio computation from line items — no LLM                                                 | `group_by_period()`, `order_periods()`, `compute_ratios_for_period()`, `compute_ratios()`                                                                                                                                                                                                            |
| `benchmarks.py`       | Deterministic sector benchmarking + multi-period trend classification — no LLM                           | `benchmark_ratios()`, `analyse_trends()`                                                                                                                                                                                                                                                                 |
| `scoring.py`          | Deterministic 13-factor scorecard → grade / band / PD / LGD / lending decision — no LLM                 | `score_case()`                                                                                                                                                                                                                                                                                             |
| `narrative.py`        | Grounded LLM credit-memo synthesis from the compacted scorecard                                           | `synthesize_credit_memo()`                                                                                                                                                                                                                                                                                 |
| `osint/search.py`     | Free DuckDuckGo web/news search wrappers + public page-text fetch                                         | `web_search()`, `news_search()`, `fetch_page_text()`, `search_available()`                                                                                                                                                                                                                           |
| `osint/sentiment.py`  | Backward-compatible `run_web_sentiment()` shim that delegates to the research agent + adapter             | `run_web_sentiment()`                                                                                                                                                                                                                                                                               |
| `research/questions.py` | Versioned mandatory bank + LLM case-specific questions + follow-up query generation                    | `load_question_bank()`, `build_research_plan()`, `generate_followup_queries()`                                                                                                                                                                                                                      |
| `research/agent.py`   | Bounded plan → search → read → answer → grade → conflict → sufficiency loop                               | `ResearchAgent`, `ResearchBudget`, `run_research()`                                                                                                                                                                                                                                                |
| `research/grading.py` | Deterministic source tier/match/recency/quality grading and excerpt selection                             | `grade_source()`, `select_excerpt()`, `canonical_url()`                                                                                                                                                                                                                                            |
| `research/contradictions.py` | Deterministic conflict detection and source-tier resolution                                        | `detect_contradictions()`                                                                                                                                                                                                                                                                          |
| `research/sufficiency.py` | Deterministic stop rule: mandatory coverage, confidence, citations, source quality, conflicts         | `evaluate_sufficiency()`                                                                                                                                                                                                                                                                            |
| `research/adapter.py` | Map a `ResearchReport` to the legacy `WebSentimentResult` scoring input                                   | `to_web_sentiment()`                                                                                                                                                                                                                                                                                |
| `pipeline.py`         | Reusable stages: extract, enrich with yfinance, build assessment, persist                                 | `extract_documents()`, `enrich_with_market_data()`, `build_assessment()`, `persist_assessment()`                                                                                                                                                                                                     |
| `orchestration/`      | Deterministic LangGraph state machine, conditional routing, trace collection, automatic/gated graphs      | `run_workflow()`, `resume_workflow()`, `is_awaiting_approval()`, `RunContext`                                                                                                                                                                                                                       |
| `policy.py`           | Deterministic autonomy boundary / `L3_conditional` policy engine                                          | `evaluate_policy()`                                                                                                                                                                                                                                                                                 |
| `critic.py`           | Deterministic memo verification and bounded rewrite loop                                                  | `critique_assessment()`, `critique_and_revise()`                                                                                                                                                                                                                                                    |
| `memory.py`           | Episodic memory from prior versions/reviews                                                               | `load_case_memory()`                                                                                                                                                                                                                                                                                |
| `actions.py`          | Inert proposed follow-up actions                                                                          | `propose_actions()`                                                                                                                                                                                                                                                                                 |
| `evaluation.py`       | Offline assessment/research regression harness and CLI                                                    | `EvaluationCase`, `evaluate_case()`, `evaluate_suite()`, `load_cases()`, `main()`                                                                                                                                                                                                                   |
| `agent_graph.py`      | Public assessment entry points; delegates orchestration to the LangGraph state machine                    | `assess_pack()`, `run_credit_assessment()`, `answer_question()`                                                                                                                                                                                                                                     |
| `reference.py`        | Illustrative sector benchmarks, PD/LGD tables, scoring thresholds (JSON-file overridable)                 | `sector_benchmarks()`, `pd_table()`, `lgd_table()`, `lgd_for_industry()`, `resolve_industry_key()`, `HIGHER_IS_BETTER`, `MATERIAL_RATIOS`, `SCORE_TO_GRADE`, `GRADE_TO_BAND`                                                                                                               |
| `app_streamlit/ui.py` | Streamlit front end — upload, run, render decision/ratios/benchmark/trend/sentiment/memo/data/trace tabs | script entry point; calls`run_credit_assessment()`                                                                                                                                                                                                                                                         |

### Planned modules (target design — not implemented)

These modules are described in `AGENTIC_UPGRADE.md` and do **not** exist in the current tree.

| Planned module | Responsibility |
|---|---|
| `agent/registry.py` | Typed tool registry, permissions, budgets, idempotency, audit |
| `agent/supervisor.py` | LLM planner/router and `plan → act → observe → reflect → re-plan` loop |
| `agent/plan.py` / `agent/state.py` | Typed plan, tasks, acceptance criteria, blackboard state |
| `documents/agent.py` | Document triage, extraction planning, validation, re-read, missing-doc requests |
| `documents/validators.py` | Balance-sheet identity, cash-flow tie-out, period/unit/currency checks |
| `documents/reconcile.py` | Cross-document and yfinance reconciliation |
| `research/planner.py` / `research/question_critic.py` | Iterative question portfolio and deterministic question critique |
| `research/search_broker.py` / `research/query_planner.py` | Structured query compilation, entity resolution, federated search, triage |
| `research/reader.py` | HTML/PDF/OCR/table reading and quote-span extraction |
| `research/evidence.py` / `research/citation_verifier.py` | Claim-and-quote evidence graph and deterministic citation verification |
| `research/adapters/` | DuckDuckGo plus primary-source adapters (registry, exchange, sanctions, GLEIF, …) |
| `memory/store.py` / `memory/retrieval.py` | Working/episodic/semantic/procedural memory and retrieval |
| `actions/executor.py` / `actions/permissions.py` | Permissioned safe actions, approvals, idempotency, audit |
| `orchestration/supervisor_graph.py` | Dynamic supervisor graph with durable Postgres checkpointer |

### Schema tables (`schemas.py`, plus `doc_index.PageChunk`)

**Controlled vocabularies (enums)**

| Enum                   | Values                                                                                                                                                                                                                                                                      |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `StatementType`      | `balance_sheet`, `income_statement`, `cash_flow_statement`, `notes`, `other`                                                                                                                                                                                      |
| `AuditOpinion`       | `clean`, `qualified`, `adverse`, `disclaimer`, `unknown`                                                                                                                                                                                                          |
| `PeriodType`         | `annual`, `interim`, `quarterly`                                                                                                                                                                                                                                      |
| `RatingGrade`        | `AAA`, `AA`, `A`, `BBB`, `BB`, `B`, `CCC`, `CC`, `C`, `D`                                                                                                                                                                                               |
| `RiskBand`           | `investment_grade_strong`, `investment_grade`, `sub_investment_grade`, `speculative`, `distressed`, `default`                                                                                                                                                   |
| `LendingDecision`    | `approve`, `approve_with_conditions`, `refer_credit_committee`, `decline`                                                                                                                                                                                           |
| `RatingFactorType`   | `leverage`, `liquidity`, `profitability`, `debt_service_coverage`, `cash_flow_quality`, `deteriorating_trend`, `sector_underperformance`, `size_scale`, `jurisdiction`, `audit_quality`, `off_balance_sheet`, `adverse_media`, `market_sentiment` |
| `SentimentDimension` | `general_news`, `financial_performance`, `adverse`, `credit_distress`, `governance`, `market_view`                                                                                                                                                              |
| `StandardLabel`      | Fixed vocabulary the LLM maps every printed line-item label onto (28 values spanning income statement, balance sheet and cash-flow rows, plus`other`) — see `ratios.py`'s consumers for the subset that drives ratio computation.                                      |

**`CompanyMetadata`**

| Field                     | Type              | Description                                                                           |
| ------------------------- | ----------------- | ------------------------------------------------------------------------------------- |
| `company_name`          | `Optional[str]` | Legal/trading name                                                                    |
| `legal_entity_type`     | `Optional[str]` | e.g. "Private Limited", "PLC"                                                         |
| `industry`              | `Optional[str]` | Free text; resolved to a benchmark profile key by`reference.resolve_industry_key()` |
| `sub_industry`          | `Optional[str]` | Free text                                                                             |
| `country`               | `Optional[str]` | Country of incorporation / operation                                                  |
| `registration_number`   | `Optional[str]` | Company registry number                                                               |
| `years_in_operation`    | `Optional[int]` |                                                                                       |
| `employee_count`        | `Optional[int]` |                                                                                       |
| `auditor`               | `Optional[str]` | Name of the auditing firm                                                             |
| `audit_opinion`         | `AuditOpinion`  | Default`UNKNOWN`; drives the scorecard's hard-stop check                            |
| `reporting_currency`    | `Optional[str]` |                                                                                       |
| `management_commentary` | `Optional[str]` | Forward-looking/outlook text from MD&A, ≤600 chars                                   |
| `page`                  | `Optional[int]` | Source page                                                                           |

**`LineItem`**

| Field                  | Type                | Description                                                                 |
| ---------------------- | ------------------- | --------------------------------------------------------------------------- |
| `label`              | `str`             | Line-item label exactly as printed                                          |
| `standardised_label` | `StandardLabel`   | Default`OTHER`; the ratio engine's join key                               |
| `value`              | `Optional[float]` | Numeric value in`unit`s of `currency`; `None` if illegible            |
| `currency`           | `Optional[str]`   |                                                                             |
| `unit`               | `str`             | `"absolute"` \| `"thousands"` \| `"millions"`, default `"absolute"` |
| `period`             | `str`             | e.g.`"FY2023"`, `"Q2-2024"`                                             |
| `period_type`        | `PeriodType`      | Default`ANNUAL`                                                           |
| `statement_type`     | `StatementType`   | Default`OTHER`                                                            |
| `page`               | `Optional[int]`   | Source page                                                                 |
| `source_snippet`     | `Optional[str]`   | Original label text, or`"yfinance:<TICKER>"` provenance tag               |

**`NoteItem`**

| Field           | Type                | Description                                                                                                   |
| --------------- | ------------------- | ------------------------------------------------------------------------------------------------------------- |
| `category`    | `str`             | `operating_lease` \| `guarantee` \| `litigation` \| `related_party` \| `going_concern` \| `other` |
| `description` | `str`             |                                                                                                               |
| `amount`      | `Optional[float]` |                                                                                                               |
| `currency`    | `Optional[str]`   |                                                                                                               |
| `page`        | `Optional[int]`   |                                                                                                               |

**`FacilityRequest`**

| Field             | Type                | Description                                                  |
| ----------------- | ------------------- | ------------------------------------------------------------ |
| `facility_type` | `Optional[str]`   | e.g.`term_loan`, `revolving_credit`, `capex`, `bond` |
| `amount`        | `Optional[float]` |                                                              |
| `currency`      | `Optional[str]`   |                                                              |
| `purpose`       | `Optional[str]`   |                                                              |
| `tenor`         | `Optional[str]`   | e.g. "5 years"                                               |
| `page`          | `Optional[int]`   |                                                              |

**`RatioValue`**

| Field              | Type                | Description                                                                                           |
| ------------------ | ------------------- | ----------------------------------------------------------------------------------------------------- |
| `name`           | `str`             | e.g.`net_debt_to_ebitda`                                                                            |
| `value`          | `Optional[float]` | `None` when a required input was missing                                                            |
| `category`       | `str`             | `leverage` \| `liquidity` \| `profitability` \| `coverage` \| `cash_flow` \| `efficiency` |
| `inputs_used`    | `List[str]`       | Standardised labels consumed                                                                          |
| `missing_inputs` | `List[str]`       | Standardised labels that were absent                                                                  |
| `pages`          | `List[int]`       | Source pages for the inputs used                                                                      |

**`FinancialRatios`** — `period: str`, `ratios: Dict[str, RatioValue]`.

**`BenchmarkComparison`**

| Field                                               | Type                | Description                                                                                                 |
| --------------------------------------------------- | ------------------- | ----------------------------------------------------------------------------------------------------------- |
| `ratio_name`                                      | `str`             |                                                                                                             |
| `company_value`                                   | `Optional[float]` |                                                                                                             |
| `sector_median` / `sector_p25` / `sector_p75` | `Optional[float]` | Sector quartile boundaries                                                                                  |
| `classification`                                  | `str`             | `above_75th` \| `above_median` \| `median` \| `below_median` \| `below_25th` \| `not_available` |
| `higher_is_better`                                | `bool`            | Default`True`; from `reference.HIGHER_IS_BETTER`                                                        |
| `is_material_gap`                                 | `bool`            | Bottom-quartile on a`reference.MATERIAL_RATIOS` member                                                    |

**`SectorBenchmarkResult`** — `industry_used: Optional[str]`, `comparisons: List[BenchmarkComparison]`, `overall_position: str` (`strong`\|`average`\|`weak`), `material_gaps: List[str]`.

**`RatioTrend`**

| Field          | Type                      | Description                                                      |
| -------------- | ------------------------- | ---------------------------------------------------------------- |
| `ratio_name` | `str`                   |                                                                  |
| `series`     | `List[Optional[float]]` | Oldest → newest values                                          |
| `periods`    | `List[str]`             | Matching period labels                                           |
| `direction`  | `str`                   | `improving` \| `stable` \| `deteriorating` \| `volatile` |
| `magnitude`  | `str`                   | `minor` \| `moderate` \| `significant`                     |
| `pct_change` | `Optional[float]`       | Newest vs. oldest, as a fraction                                 |

**`TrendAnalysis`** — `trends: List[RatioTrend]`, `overall_trajectory: str` (`improving`\|`stable`\|`deteriorating`\|`mixed`), `commentary_signal: str` (`risk`\|`neutral`\|`positive`), `notes: List[str]`.

**`RatingFactorResult`**

| Field            | Type                 | Description                                       |
| ---------------- | -------------------- | ------------------------------------------------- |
| `factor`       | `RatingFactorType` |                                                   |
| `present`      | `bool`             | Whether this factor adds risk                     |
| `severity`     | `str`              | `low` \| `medium` \| `high` \| `critical` |
| `weight`       | `float`            | Points assigned to this factor                    |
| `contribution` | `float`            | `weight × severity multiplier`                 |
| `evidence`     | `List[str]`        | Human-readable evidence lines                     |
| `pages`        | `List[int]`        | Supporting pages                                  |

**`CreditScorecard`**

| Field                      | Type                         | Description                                            |
| -------------------------- | ---------------------------- | ------------------------------------------------------ |
| `factors`                | `List[RatingFactorResult]` |                                                        |
| `raw_score`              | `float`                    | Sum of all factor contributions                        |
| `normalized_score`       | `float`                    | `min(100, raw_score)`; 100 if a hard stop fired      |
| `grade`                  | `RatingGrade`              | Default`BBB`                                         |
| `band`                   | `RiskBand`                 | Default`INVESTMENT_GRADE`                            |
| `probability_of_default` | `float`                    | From`reference.pd_table()`                           |
| `loss_given_default`     | `float`                    | Default`0.45`; from `reference.lgd_for_industry()` |
| `expected_loss_pct`      | `float`                    | `PD × LGD`                                          |
| `decision`               | `LendingDecision`          | Default`APPROVE`                                     |
| `suggested_pricing`      | `Optional[str]`            | e.g.`"Reference + 130-220 bps"`                      |
| `conditions`             | `List[str]`                | Suggested covenants                                    |
| `hard_stop_reason`       | `Optional[str]`            | Set on disclaimer/adverse opinion or going concern     |

**`CreditMemo`** — `executive_summary: str`, `financial_analysis: str`, `key_strengths / key_risks / mitigants / recommended_covenants / monitoring_triggers: List[str]`.

**`CompanySeed`** — `company_name: str`, `aliases: List[str]`, `country / industry / ticker / search_region: Optional[str]`.

**`WebEvidenceItem`** — `dimension: SentimentDimension`, `query: str`, `title / url / snippet / published: Optional[str]`, `source: str` (`web`\|`news`).

**`WebAdverseFinding`** — `category: str`, `summary: str`, `severity: str` (default `medium`), `url: Optional[str]`.

**`WebSentimentResult`**

| Field                         | Type                        | Description                                                                   |
| ----------------------------- | --------------------------- | ----------------------------------------------------------------------------- |
| `seed`                      | `CompanySeed`             |                                                                               |
| `disambiguation_confidence` | `str`                     | `low` \| `medium` \| `high` — are these results about *this* company |
| `overall_sentiment`         | `str`                     | `positive` \| `neutral` \| `mixed` \| `negative`                      |
| `sentiment_summary`         | `str`                     | ≤3-sentence synthesis                                                        |
| `adverse_findings`          | `List[WebAdverseFinding]` |                                                                               |
| `positive_highlights`       | `List[str]`               |                                                                               |
| `evidence`                  | `List[WebEvidenceItem]`   | Raw collected evidence                                                        |
| `citations`                 | `List[str]`               | Up to 25 evidence URLs                                                        |
| `data_gaps`                 | `List[str]`               |                                                                               |

**`DataReconciliation`**

| Field                                                                         | Type              | Description                                                   |
| ----------------------------------------------------------------------------- | ----------------- | ------------------------------------------------------------- |
| `ticker`                                                                    | `Optional[str]` |                                                               |
| `yfinance_attempted` / `yfinance_available`                               | `bool`          | Whether a ticker was given / the library importable           |
| `doc_line_items` / `yfinance_line_items` / `cells_filled_from_yfinance` | `int`           | Counts                                                        |
| `filled`                                                                    | `List[str]`     | e.g.`"revenue [FY2022] = 450 (yfinance:X)"`                 |
| `discrepancies`                                                             | `List[str]`     | Doc-vs-yfinance value mismatches beyond`YF_DISCREPANCY_TOL` |
| `ratio_gaps`                                                                | `List[str]`     | Ratios still uncomputable, and why                            |
| `notes`                                                                     | `List[str]`     |                                                               |

**`CreditAssessment`** (top-level result) — `company: CompanyMetadata`, `facility: FacilityRequest`, `line_items: List[LineItem]`, `notes: List[NoteItem]`, `periods: List[str]`, `ratios_by_period: List[FinancialRatios]`, `benchmark: SectorBenchmarkResult`, `trend: TrendAnalysis`, `scorecard: CreditScorecard`, `memo: CreditMemo`, `web_sentiment: Optional[WebSentimentResult]`, `reconciliation: Optional[DataReconciliation]`, `research: Optional[ResearchReport]`, `memory: Optional[CaseMemory]`, `critique: Optional[Critique]`, `policy: Optional[PolicyDecision]`, `actions: List[AgentAction]`, `agent_trace: List[AgentStep]`.

**`PageChunk`** (`doc_index.py`) — `page_number: int`, `text: str`, `doc_name: str` (default `""`).

### Function signature tables — critical pipeline functions

**Extraction (`extraction.py`) — each makes exactly 1 LLM call**

| Function                     | Inputs                                | Output              | Key side effects                                    |
| ---------------------------- | ------------------------------------- | ------------------- | --------------------------------------------------- |
| `extract_company_metadata` | `index: PageIndex`                  | `CompanyMetadata` | 1 LLM call; 1 embedding query via`index.search()` |
| `extract_line_items`       | `index: PageIndex`, `k: int = 10` | `List[LineItem]`  | 1 LLM call; 1 embedding query                       |
| `extract_notes`            | `index: PageIndex`, `k: int = 6`  | `List[NoteItem]`  | 1 LLM call; 1 embedding query                       |
| `extract_facility_request` | `index: PageIndex`                  | `FacilityRequest` | 1 LLM call; 1 embedding query                       |

**Ingestion & indexing (`doc_index.py`)**

| Function / method      | Inputs                         | Output              | Key side effects                                           |
| ---------------------- | ------------------------------ | ------------------- | ---------------------------------------------------------- |
| `load_pack_as_pages` | `pdf_paths: List[str]`       | `List[PageChunk]` | Reads PDFs from disk via PyMuPDF; no network               |
| `PageIndex.__init__` | `pages: List[PageChunk]`     | `PageIndex`       | 1 embedding call (`embed_documents`, batches every page) |
| `PageIndex.search`   | `query: str`, `k: int = 5` | `List[PageChunk]` | 1 embedding call (`embed_query`) per invocation          |

**Market data & ratio/benchmark/trend (deterministic — no LLM, no embeddings)**

| Function               | Inputs                                                                                                    | Output                                      | Key side effects                              |
| ---------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------- | --------------------------------------------- |
| `fetch_fundamentals` | `ticker: str`, `max_years: int = 5`                                                                   | `Tuple[List[LineItem], CompanyMetadata]`  | Network call to Yahoo Finance via`yfinance` |
| `compute_ratios`     | `line_items: List[LineItem]`                                                                            | `Tuple[List[str], List[FinancialRatios]]` | Pure function                                 |
| `benchmark_ratios`   | `latest: FinancialRatios`, `industry: Optional[str]`                                                  | `SectorBenchmarkResult`                   | Pure function                                 |
| `analyse_trends`     | `periods: List[str]`, `ratios_by_period: List[FinancialRatios]`, `commentary: Optional[str] = None` | `TrendAnalysis`                           | Pure function                                 |

**Research (`research/`)**

| Function                 | Inputs                                                     | Output                    | Key side effects                                                               |
| ------------------------ | ---------------------------------------------------------- | ------------------------- | ------------------------------------------------------------------------------ |
| `build_research_plan`  | `seed: CompanySeed`, optional LLM/company/memory/red flags | `ResearchPlan`          | 1 LLM call for case-specific questions; deterministic fallback                 |
| `ResearchAgent.run`    | configured agent                                           | `ResearchReport`        | Bounded web/news searches, page reads, per-question LLM calls, 0–1 follow-up LLM call |
| `grade_source`         | seed, title, URL, snippet, date, excerpt                   | `SourceGrade`           | Pure function                                                                  |
| `detect_contradictions`| findings + evidence + declared conflicts                    | `List[ResearchContradiction]` | Pure function                                                            |
| `evaluate_sufficiency` | plan + findings + conflicts + evidence                     | sufficiency result      | Pure function                                                                  |
| `to_web_sentiment`     | `ResearchReport`                                           | `WebSentimentResult`    | Pure adapter; no scoring change                                                |

**Scoring, narrative & verification**

| Function                   | Inputs                                                                                                                                                                                                                                   | Output              | Key side effects      |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | --------------------- |
| `score_case`             | `ratios_by_period: List[FinancialRatios]`, `benchmark: SectorBenchmarkResult`, `trend: TrendAnalysis`, `company: CompanyMetadata`, `notes: List[NoteItem]`, `latest_revenue: Optional[float] = None`, `web_sentiment=None` | `CreditScorecard` | Pure function, no I/O |
| `synthesize_credit_memo` | `assessment: CreditAssessment`, optional critique feedback                                                                                                                 | `CreditMemo`      | 1 LLM call            |
| `critique_assessment`    | `assessment: CreditAssessment`                                                                                                                                             | `Critique`        | Pure function         |
| `critique_and_revise`    | assessment, optional LLM/rewrite                                                                                                                                           | `Critique`        | 0–1 memo LLM call     |
| `evaluate_policy`        | assessment + whether research was requested                                                                                                                                | `PolicyDecision`  | Pure function         |
| `propose_actions`        | assessment                                                                                                                                                                 | `List[AgentAction]` | Pure function       |

**Orchestration (`orchestration/` + `agent_graph.py`)**

| Function                  | Inputs                                                                                                                                                     | Output                                                                      | Key side effects                                                                                                                                                                   |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run_workflow`          | `RunContext` + `pdf_paths`, `company_name`, `ticker`, `search_region`, `enable_web_sentiment`                                                            | `CreditAssessment`                                                        | LangGraph run; conditional extraction/research; research agent; memo; critic; policy; persistence; checkpoint |
| `assess_pack`           | `session`, `version`, same assessment inputs as `run_workflow`, optional `require_human_approval`                                                       | `CreditAssessment`                                                        | Builds `RunContext` and delegates to `run_workflow` |
| `run_credit_assessment` | same as`assess_pack` plus `question: str = ""`                                                                                                         | `Dict[str, Any]` (`assessment`, `answer`, `reasoning`, `metrics`, `version_id`) | Wraps`assess_pack`; +1 LLM call if `question` is supplied (`answer_question`)                                                                                              |

### Sequence diagram — actual call order through `agent_graph`

```mermaid
sequenceDiagram
    participant U as Analyst (UI / CLI)
    participant AG as orchestration/
    participant IDX as doc_index.PageIndex
    participant EX as extraction.py
    participant MK as marketdata.py
    participant RS as research/
    participant RT as ratios.py
    participant BM as benchmarks.py
    participant SC as scoring.py
    participant NA as narrative.py
    participant CR as critic.py
    participant PO as policy.py
    participant LLM as LLM API
    participant EMB as Embedding API

    U->>AG: run_credit_assessment(pdfs, question, ticker, company_name)
    AG->>IDX: load_pack_as_pages() [deterministic]
    AG->>IDX: PageIndex(pages)
    IDX->>EMB: embed_documents(all pages) [1 call]

    Note over AG,LLM: LLM Call 1 — company metadata
    AG->>EX: extract_company_metadata(index)
    EX->>IDX: search(META_QUERY)
    IDX->>EMB: embed_query
    EX->>LLM: invoke([system, user])
    LLM-->>AG: CompanyMetadata

    Note over AG,LLM: LLM Call 2 — line items
    AG->>EX: extract_line_items(index)
    EX->>LLM: invoke([system, user])
    LLM-->>AG: List[LineItem]

    Note over AG,LLM: LLM Call 3 — notes
    AG->>EX: extract_notes(index)
    EX->>LLM: invoke([system, user])
    LLM-->>AG: List[NoteItem]

    Note over AG,LLM: LLM Call 4 — facility request
    AG->>EX: extract_facility_request(index)
    EX->>LLM: invoke([system, user])
    LLM-->>AG: FacilityRequest

    opt ticker supplied
        AG->>MK: fetch_fundamentals(ticker) [deterministic, network only]
        MK-->>AG: (yf_items, yf_meta)
        AG->>AG: merge + cross-check + ratio gaps [deterministic]
    end

    opt company known & research enabled
        AG->>RS: ResearchAgent.run(seed, financial context, memory)
        RS->>RS: mandatory bank + LLM case-specific questions
        loop bounded iterations
            RS->>RS: web/news search [DuckDuckGo]
            RS->>RS: read pages + deterministic source grading
            Note over RS,LLM: one analysis call per question
            RS->>LLM: answer from numbered evidence only
            RS->>RS: validate citations + detect contradictions + sufficiency
            opt insufficient and budget remains
                RS->>LLM: propose follow-up queries
            end
        end
        RS-->>AG: ResearchReport -> WebSentimentResult adapter
    end

    AG->>RT: compute_ratios(line_items) [deterministic]
    RT-->>AG: (periods, ratios_by_period)
    AG->>BM: benchmark_ratios(latest, industry) [deterministic]
    BM-->>AG: SectorBenchmarkResult
    AG->>BM: analyse_trends(periods, ratios_by_period) [deterministic]
    BM-->>AG: TrendAnalysis
    AG->>SC: score_case(ratios, benchmark, trend, company, notes, web_sentiment) [deterministic]
    SC-->>AG: CreditScorecard

    Note over AG,LLM: memo LLM call
    AG->>NA: synthesize_credit_memo(assessment)
    NA->>LLM: invoke([system, user])
    LLM-->>AG: CreditMemo
    AG->>CR: critique_assessment(assessment) [deterministic]
    opt critic failed and LLM available
        AG->>NA: rewrite with critique feedback
        NA->>LLM: invoke([system, user])
        LLM-->>AG: revised CreditMemo
        AG->>CR: re-check
    end
    AG->>PO: evaluate_policy(assessment) [deterministic]
    PO-->>AG: PolicyDecision + proposed actions

    opt question supplied
        Note over AG,LLM: case Q&A call
        AG->>LLM: invoke([system, user]) via answer_question
        LLM-->>AG: answer text
    end

    AG-->>U: {assessment, answer, reasoning, metrics, version_id}
```

---

## Running the Agent

```bash
cd Credit_Risk_Assesment_Agent
pip install -r requirements.txt
cp .env.example .env  # fill in LLM_ENDPOINT, LLM_API_KEY, etc.
streamlit run app_streamlit/ui.py
```

Or from the command line:

```bash
python -m credit_risk.agent_graph report_2023.pdf report_2022.pdf \
    --company "Acme Manufacturing Ltd" \
    --ticker ACME \
    --region uk-en \
    -- "What is the main credit risk?"
```

---

## Related Documents

| Document | Purpose |
|---|---|
| `README.md` | Quick start, current architecture, API, and roadmap summary |
| `AGENTIC_UPGRADE.md` | Pure-agentic target design, gap analysis, and phased roadmap (planned, not implemented) |
| `CASE_STUDY.md` | Interview-format product case study |
| `NEW_CASE_STUDY.md` | Engineering replication guide and known gaps |
| `REQUIREMENTS.md` | Functional, non-functional, and business requirements |
