# Credit Risk Assessment Agent

**SME through Large-Corporate internal rating from financial statements** — deterministic scorecard, grounded LLM extraction, credit memo, and audit trail.

---

## Overview

This agent automates the end-to-end credit assessment workflow:

1. **Ingest** — Upload one or more PDFs (audited accounts, interims, info memo)
2. **Extract** — LLM (Gemini `gemini-3.5-flash-lite` via plain `requests`) reads statements, transcribes line items, maps to standard labels
3. **Enrich** — Optional yfinance fallback fills missing cells; optional company name enables public-source research
4. **Research** — A question-driven agent plans mandatory policy questions plus case-specific questions, searches web/news, reads pages, grades sources, allow-lists citations to retrieved evidence, detects contradictions, and loops until a deterministic sufficiency gate passes or its budget is exhausted
5. **Compute** — Deterministic ratios (`ratios.py`), sector benchmarks (`benchmarks.py`), trend analysis
6. **Score** — Fixed-weight scorecard → internal rating (AAA…D) → PD/LGD/EL → lending decision
7. **Memo + critic** — Grounded narrative memo, then a deterministic critic checks every number, the grade, the decision, hard stops, and research findings; a failing memo is rewritten once
8. **Review** — Human-in-the-loop: approve / correct / reject with full audit trail

All arithmetic and credit decisions are **reproducible** — the same inputs always produce the same rating and lending decision. Research and memo text are model-generated and therefore vary; they are recorded as evidence and explanation, never as the decision.

> **Agentic maturity (current build):** this is a **bounded agentic workflow**, not a pure
> agentic system. Two parts are genuinely agentic — grounded extraction with real tool
> calls, and the question-driven research loop. The orchestration control plane is still a
> fixed LangGraph state machine. The target design, gap analysis, and phased roadmap for a
> pure-agentic investigation layer are in **[AGENTIC_UPGRADE.md](AGENTIC_UPGRADE.md)**.

---

## Agentic Architecture

### Current build — bounded agentic workflow

The workflow is a LangGraph state machine with conditional routing:

```mermaid
flowchart TD
    P[plan] -->|PDFs present| E[extract documents]
    P -->|no PDFs| N[enrich market data]
    E --> N
    N -->|company known + research enabled| R[research agent]
    N -->|research skipped| S[score]
    R --> S[deterministic ratios / benchmark / trend / scorecard]
    S --> M[write grounded memo]
    M --> C[critic: numbers, grade, decision, hard stops, research]
    C -->|failed + LLM available| M
    C --> O[policy boundary]
    O --> D[persist assessment]
    D --> F[finalize / human-review gate]

    subgraph Research loop
        R --> Q[mandatory + one-shot LLM case questions]
        Q --> W[web + news searches]
        W --> L[read and grade top pages]
        L --> A[grounded answer with allow-listed citations]
        A --> X[detect contradictions + sufficiency gate]
        X -->|not sufficient - add follow-up queries| W
    end
```

**What is agentic today:**

- **Extraction** — four grounded extractors each use `search_pages` / `get_page` through a
  bounded tool loop (`credit_risk/tool_loop.py`), choose which pages to read, and can retry.
- **Research** — the research agent plans mandatory plus case-specific questions, searches,
  reads, grades sources, asks the model to answer from evidence, detects contradictions,
  scores sufficiency, and runs another pass with new queries.

**What is still fixed today:**

- `orchestration/graph.py` hardcodes the node order; `plan_node` selects the first branch
  from booleans rather than building a plan.
- `research/questions.py` generates at most four dynamic questions once, primarily from red
  flags; `research/agent.py` can add follow-up **queries**, not new **questions**.
- Research is DuckDuckGo-only via `osint/search.py`, with a budget of four results per query,
  two page reads per question, and 4,000-character HTML-only page reads.
- Citations are URL-level and the model’s `status` is trusted if an allowed URL is cited;
  the cited text is not independently checked against the claim.
- `actions.py` records inert proposals; nothing is executed externally.
- `memory.py` loads prior-version summaries; it does not learn from reviewer corrections.
- The LangGraph checkpointer is in-process `MemorySaver`; a restart loses the checkpoint.

**What the LLM decides today:** what case-specific questions to add, which queries to run,
which evidence to read, how to answer a question from that evidence, and how to write the
memo.

**What Python owns:** source tiers/credibility, company-match scoring, citation
allow-listing, contradiction resolution by source quality, the sufficiency stop rule, ratio
arithmetic, scorecard weights, hard stops, grading, PD/LGD/EL, policy enforcement,
persistence, and the deterministic critic.

**Bounded autonomy:** the policy engine (`policy.py`) returns an explicit autonomy decision,
normally `L3_conditional`. It can propose actions such as requesting documents, resolving
contradictions, or referring to committee, but it cannot disburse funds, clear a hard stop,
or override the deterministic grade. The existing `POST /assessments/{id}/review` endpoint
remains the production human boundary; a LangGraph `interrupt_before=["finalize"]` gate is
available for synchronous/CLI runs that need a true pause and resume.

**Memory and audit:** prior versions of the same borrower are loaded as episodic memory;
every workflow step is persisted as an `AgentStep` in `raw_result`; research questions,
sources, findings, contradictions, critique, policy, and proposed actions are all
inspectable through the assessment and `/research` / `/audit` endpoints.

### Target — pure-agentic investigation

The target is **not** “the LLM computes the rating.” It is:

> **The LLM owns the investigation — what to ask, where to look, what to read, what to
> verify, and when evidence is sufficient. Deterministic tools own the numbers, the rating,
> the limits, and the policy boundary.**

The two highest-leverage changes are **iterative question generation** and a **rigorous
search broker**. Mandatory questions stay policy-owned, but the model will add, prioritize,
and retire case-specific questions after extraction, search results, contradictions,
sufficiency gaps, and human feedback. Search becomes a brokered operation — entity
resolution, structured queries, primary-source adapters, result triage, source diversity,
and a search critic — instead of a single DuckDuckGo call.

| Capability | Current build | Target |
|---|---|---|
| Control flow | Fixed graph edges | LLM supervisor plans and chooses the next task/tool |
| Questions | Mandatory bank + max 4 one-shot dynamic questions | Iterative question portfolio with a question critic |
| Search | DuckDuckGo only | Query compiler + entity resolution + federated primary sources |
| Evidence | URL-level citations | Claim-and-quote graph with deterministic citation verification |
| Extraction | Four fixed extractors | Document agent that classifies, plans, validates, re-reads, asks for missing docs |
| Analysis | Fixed pipeline | Deterministic analysis tools the agent chooses |
| Memory | Prior-version summary | Working / episodic / semantic / procedural memory, learns from reviews |
| Actions | Inert proposals | Permissioned executable actions with approvals |
| State | In-memory checkpointer | Durable Postgres checkpoints, replay, crash recovery |
| Evaluation | Output regression | Trajectory, tool-use, search-recall, citation-precision, fault injection |

The full design — including the question planner v2, search broker, evidence graph, memory,
action executor, durable state, evaluation, security, and definition of done — is in
**[AGENTIC_UPGRADE.md](AGENTIC_UPGRADE.md)**.

### Roadmap at a glance

| Phase | Scope | Exit criterion |
|---|---|---|
| **0 — Foundations** | Tool registry, typed plan/state, durable checkpointer, tracing, budgets, fake-tool harness | Every tool call is audited; a killed run can resume |
| **1 — Research & search** | Iterative question planner, search broker, reader, evidence graph, citation verifier, research critic | Finds known adverse events on a golden set; no claim without a verified quote |
| **2 — Documents & analysis** | Document agent, extraction verifier, OCR/table fallback, reconciliation, analysis tools | Extraction self-validates; agent chooses case-relevant analyses |
| **3 — Supervisor, memory, actions** | LLM supervisor with re-planning, memory v2, safe action executor, human-in-the-loop tools | No fixed sequence; safe actions execute with audit |
| **4 — Continuous & production** | Event triggers, watchlist, agent console, streaming API, RBAC, fault injection | Proactive, resilient, trajectory-evaluated operation |

These phases are **planned, not implemented**. The current API, modules, and behavior remain
as documented below until each phase ships.

---

## Quick Start

```bash
# 1) Clone & enter
cd Credit_Risk_Assesment_Agent

# 2) Install deps
pip install -r requirements.txt

# 3) Configure (copy .env.example → .env and fill in)
cp .env.example .env
# Required: GEMINI_API_KEY, PG_*, REDIS_* (optional)

# 4) Start Postgres (with pgvector) and Redis, then init schema
python -c "from credit_risk.db.models import init_schema; init_schema()"

# 5a) Run API
uvicorn credit_risk.api.main:app --reload --host 0.0.0.0 --port 8000

# 5b) Run Streamlit UI (in another terminal)
streamlit run app_streamlit/ui.py
```

**Open** `http://localhost:8501` — the UI talks to the API at `http://localhost:8000`.

---

## Project Structure

```
Credit_Risk_Assesment_Agent/
├── credit_risk/
│   ├── api/              # FastAPI: start, status/result, rerun, question, review, audit, research, resume
│   ├── db/               # SQLAlchemy + pgvector models, session, persistence
│   ├── research/         # Question-driven research agent (plan, search, read, grade, contradictions, sufficiency)
│   ├── orchestration/    # Deterministic LangGraph state machine: state, nodes, automatic and gated graphs
│   ├── osint/            # DuckDuckGo/page-fetch wrappers + compatibility sentiment shim
│   ├── extraction.py     # Grounded LLM extraction (line items, metadata, notes, facility)
│   ├── pipeline.py       # Reusable extraction, market-data, scoring, and persistence stages
│   ├── ratios.py         # Deterministic financial ratios from LineItems
│   ├── benchmarks.py     # Sector quartiles + multi-period trend classification
│   ├── scoring.py        # Fixed-weight scorecard → grade, band, PD/LGD, decision
│   ├── narrative.py      # Grounded credit memo synthesis
│   ├── critic.py         # Deterministic memo checks + bounded rewrite loop
│   ├── policy.py         # Autonomy boundary / policy engine
│   ├── memory.py         # Episodic memory from prior versions and reviews
│   ├── actions.py        # Inert proposed actions (request docs, refer to committee, …)
│   ├── evaluation.py     # Offline regression harness for deterministic + research outcomes
│   ├── agent_graph.py    # Public assessment entry points: run_credit_assessment, answer_question
│   ├── tool_loop.py      # Bounded LangChain tool-calling loop (search_pages/get_page)
│   ├── tools.py          # LangChain tools bound to per-assessment PgPageIndex
│   ├── llm_json.py       # JSON parsing + product-extraction demo (prompt|Gemini|JsonOutputParser)
│   ├── config.py         # Gemini (requests) + OpenAIEmbeddings from env
│   ├── llm_validation.py # Correctness gates (classification/extraction/suggestion)
│   └── schemas.py        # Pydantic domain models (LineItem, CreditAssessment, ResearchReport, …)
├── app_streamlit/ui.py   # Streamlit UI (pure HTTP client of the API)
├── tests/                # pytest suites (research, orchestration, workflow, evaluation, …)
├── examples/
│   └── parse_product_gemini.py   # Standalone Gemini product-extraction demo
├── requirements.txt
├── pyproject.toml
├── .env.example
├── AGENTIC_UPGRADE.md    # Target pure-agentic design, gap analysis, and roadmap (planned)
├── CASE_STUDY.md         # Full product spec
└── DOCUMENTATION.md      # Architecture deep-dive
```

> **Planned, not built:** the target `agent/`, `documents/`, `memory/`, and `actions/`
> packages, the research search broker/adapters, the evidence graph, and the durable
> supervisor are described in `AGENTIC_UPGRADE.md`. They do not exist in the current tree.

---

## Key Commands

| Task | Command |
|------|---------|
| Install deps | `pip install -r requirements.txt` |
| Run API | `uvicorn credit_risk.api.main:app --reload --host 0.0.0.0 --port 8000` |
| Run Streamlit UI | `streamlit run app_streamlit/ui.py` |
| Init DB schema | `python -c "from credit_risk.db.models import init_schema; init_schema()"` |
| Run tests | `pytest tests/ -v` |
| Run offline evaluation | `python -m credit_risk.evaluation cases.json` |
| Lint (ruff) | `ruff check . && ruff format --check .` |
| Lint fix | `ruff check --fix . && ruff format .` |
| Product demo | `python examples/parse_product_gemini.py` (reads `GEMINI_API_KEY` from env) |

---

## Environment Variables (`.env`)

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | **Required** — Gemini API key for chat LLM | — |
| `LLM_MODEL_NAME` | Gemini model | `gemini-3.5-flash-lite` |
| `LLM_TEMPERATURE` | Determinism (0.0 for credit) | `0.0` |
| `LLM_MAX_TOKENS` | Max output tokens | `4096` |
| `EMBED_MODEL_NAME` | Embedding model (OpenAI-compatible gateway) | `openai.text-embedding-3-small` |
| `LLM_ENDPOINT` | OpenAI-compatible base URL (for embeddings) | `""` |
| `PG_HOST/PORT/USER/PASSWORD/DATABASE` | Postgres connection | `127.0.0.1:5433` |
| `REDIS_HOST/PORT/DB` | Redis for live phase tracking (optional) | `127.0.0.1:6379/0` |
| `CREDIT_RISK_API_BASE_URL` | Streamlit → API base URL | `http://localhost:8000` |
| `OSINT_REGION` | DuckDuckGo search region | `wt-wt` |
| `OSINT_TIMEOUT` | Page-fetch timeout (seconds) | `10` |
| `YF_DISCREPANCY_TOL` | Document-vs-yfinance discrepancy threshold | `0.02` |

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/assessments` | Create assessment (upload PDFs, optional company seed / ticker; `require_human_approval=true` enables the graph approval gate) |
| `GET` | `/assessments/{id}` | Full assessment (scorecard, memo, ratios, research, trace) |
| `GET` | `/assessments/{id}/status` | Live phase (Redis) or durable status (Postgres) |
| `POST` | `/assessments/{id}/rerun` | Rerun with same docs (creates new version) |
| `POST` | `/assessments/{id}/question` | Ask a follow-up question grounded in the assessment (the UI may label this "Ask") |
| `POST` | `/assessments/{id}/review` | Submit review: approve / correct / reject |
| `GET` | `/assessments/{id}/audit` | Full evidence/reasoning trace, including research, critique, policy, actions and agent steps |
| `GET` | `/assessments/{id}/research` | Research plan, questions, evidence, findings, contradictions, policy, critic and trace |
| `POST` | `/assessments/{id}/resume` | Resume a gated (`require_human_approval=true`) run paused before finalization (same process only) |
| `GET` | `/health` | Liveness probe |

**Planned endpoints — target design, not implemented:**

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/assessments/{id}/plan` | Current plan, tasks, and status |
| `GET` | `/assessments/{id}/trace` | Full tool/LLM execution trace |
| `GET` | `/assessments/{id}/evidence` | Claim-and-quote evidence graph |
| `POST` | `/assessments/{id}/steer` | Add a question, pin/exclude a source, request deeper research |
| `GET` | `/assessments/{id}/actions` | Proposed and executed actions |
| `POST` | `/assessments/{id}/actions/{action_id}/approve` | Approve a pending action |
| `GET` | `/assessments/{id}/stream` | Live progress stream |

---

## Docker

```bash
# Build
docker build -t credit-risk-api:latest .

# Run (requires external Postgres + Redis; pass via --env-file .env)
docker run -p 8000:8000 --env-file .env credit-risk-api:latest
```

---

## Tech Stack

| Layer | Tech |
|-------|------|
| LLM | Gemini via plain `requests` (`gemini-3.5-flash-lite`) |
| Embeddings | `langchain_openai.OpenAIEmbeddings` (OpenAI-compatible gateway) |
| Framework | `langchain-core`, `langgraph` state machine (`MemorySaver`, conditional graph, optional interrupt) |
| DB | PostgreSQL + `pgvector` (via `psycopg[binary]`, `sqlalchemy`) |
| Cache/Phase | Redis (optional, degrades gracefully) |
| API | FastAPI, Uvicorn |
| UI | Streamlit (HTTP client) |
| PDF | PyMuPDF (`fitz`) |
| Search | `ddgs` (DuckDuckGo), `requests` + `beautifulsoup4` |
| Logging | JSON + OpenTelemetry trace correlation |

**Planned for the pure-agentic upgrade:** Postgres checkpointer, typed tool registry,
search broker + primary-source adapters, claim-and-quote evidence graph, durable human
tasks, and trajectory-level evaluation. See `AGENTIC_UPGRADE.md`.

---

## Related Docs

- `AGENTIC_UPGRADE.md` — Current-vs-target gap analysis, pure-agentic design, and roadmap
- `CASE_STUDY.md` — Product requirements, NFRs, data flows
- `DOCUMENTATION.md` — Architecture, module guide, extension points
- `NEW_CASE_STUDY.md` — Updated spec with review workflow

---

## License

MIT — see `LICENSE` in repo root.