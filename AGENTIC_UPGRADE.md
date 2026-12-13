# Credit Risk Assessment Agent — Pure-Agentic Upgrade

> **Status: target design and roadmap — not implemented.**
>
> The current build is a **bounded agentic workflow**, not a pure agentic system. It has
> two genuine agent loops — grounded document extraction with real tool calls, and a
> question-driven research loop — but the control plane is a fixed LangGraph state machine,
> question generation is one-shot, search is DuckDuckGo-only, citations are URL-level, and
> actions are inert records.
>
> This document defines what “pure agentic” means for this agent, the gap between the
> current build and that target, the target architecture, and a phased implementation
> roadmap. Nothing in this document should be read as already built unless it also appears
> in `README.md` or `DOCUMENTATION.md` without a “planned” / “target” label.

---

## 1. What “pure agentic” means here

For a regulated credit system, “pure agentic” does **not** mean “the LLM decides the
rating.” It means:

> **The LLM owns the investigation — what to ask, where to look, what to read, what to
> verify, and when the evidence is sufficient. Deterministic tools own the numbers, the
> rating, the limits, and the policy boundary.**

The agentic control plane must be able to:

1. **Plan** — decompose the goal into tasks with dependencies and acceptance criteria.
2. **Act** — choose and call tools, not follow a hardcoded sequence.
3. **Observe** — read structured tool results and update its state.
4. **Reflect** — detect gaps, conflicts, weak evidence, and failed tools.
5. **Re-plan** — add questions, change sources, re-extract, re-score, or ask a human.
6. **Remember** — use prior cases, reviewer corrections, and learned source reliability.
7. **Act with bounded autonomy** — execute safe actions with permissions and approvals.
8. **Stop for the right reason** — a deterministic sufficiency/policy gate, not a fixed
   iteration count alone.

The following stay deterministic and are **not** delegated to the model:

- ratio arithmetic, benchmarking, trend classification
- scorecard weights, grade, band, PD/LGD/EL, lending decision
- hard stops, risk limits, policy decisions
- source tiering, citation allow-listing, contradiction policy, sufficiency scoring
- audit logging, permissions, approval authority

That boundary is a feature. It is what makes agency defensible in credit.

---

## 2. Current maturity

| Level | Description | Current state |
|---|---|---|
| **L0** | Fixed pipeline, no tool choice | `orchestration/graph.py` control plane |
| **L1** | Tool-using steps in a fixed sequence | Four extraction agents; research stages |
| **L2** | LLM chooses the next task/tool, bounded | Partially in research; not in orchestration |
| **L3** | Plans, reflects, re-plans, uses memory | Not yet |
| **L4** | Continuous, event-driven, executes safe actions | Not yet |

Today the system is **L1 with pockets of L2**. The target is **L3–L4 for investigation**
while keeping the decision layer at deterministic **L0–L1**.

### What is genuinely agentic today

- **Extraction:** each of the four extractors uses `search_pages` / `get_page` through
  `tool_loop.py`, decides which pages to read, and can retry within a bounded tool loop.
- **Research:** `research/agent.py` plans mandatory plus case-specific questions, searches,
  reads, grades sources, asks the model to answer from evidence, detects contradictions,
  scores sufficiency, and runs another pass with new queries.

### What is still fixed today

- `orchestration/graph.py` hardcodes the node order.
- `orchestration/nodes.py::plan_node` selects the first branch from booleans; it does not
  build a plan.
- `research/questions.py` generates at most **4** dynamic questions, **once**, primarily
  from red flags.
- `research/agent.py::_expand_queries` adds **queries** after a weak pass; it cannot add
  new **questions** from what it learned.
- `osint/search.py` is DuckDuckGo-only. The research budget requests 4 results per query,
  2 page reads per question, and 4,000-character HTML-only page reads.
- `research/agent.py::_apply_analysis` accepts URL-level citations and trusts the model’s
  `status` if any allowed URL is cited; it does not verify that the quoted text supports
  the claim.
- `actions.py` produces inert records; nothing is executed.
- `memory.py` loads prior-version summaries; it does not learn from reviewer corrections.
- `orchestration/graph.py` uses in-process `MemorySaver`; a restart loses the checkpoint.
- `evaluation.py` evaluates final outputs, not agent trajectories or tool choices.

---

## 3. Gap map

| Capability | Current build | Pure-agentic target |
|---|---|---|
| **Control flow** | Fixed graph edges | LLM supervisor plans and chooses the next task/tool |
| **Planning** | `plan_node` checks document/ticker booleans | Typed plan with goals, tasks, dependencies, acceptance criteria, re-planning |
| **Extraction** | Four fixed extractors | Document agent triages docs, plans extraction, validates, re-reads, asks for missing pages |
| **Research questions** | Mandatory bank + max 4 one-shot LLM questions | Iterative question portfolio: generate, critique, prioritize, add/retire from evidence |
| **Search** | DDG only, 4 results/query, 2 pages/question, 4k chars, HTML only | Search broker: query compiler, entity resolution, federated primary sources, result triage, search critic |
| **Evidence** | URL-level citations; model-declared status | Claim-and-quote-level evidence graph; deterministic citation verification |
| **Analysis** | Fixed ratio/score pipeline | Callable deterministic analysis tools; agent chooses relevant analyses |
| **Memory** | Prior versions and reviews summary | Working + episodic + semantic + procedural memory; learns from reviewer corrections |
| **Actions** | Inert `AgentAction` records | Permissioned executable actions with approvals and audit |
| **Human loop** | Post-run review; in-process interrupt | First-class `ask_human` / `request_documents` / `approve_action` tools with durable interrupt/resume |
| **State** | In-memory `MemorySaver` | Durable Postgres checkpointer, event log, replay, crash recovery |
| **Observability** | Node-level `AgentStep`; run metrics | Per-tool/per-LLM spans, tokens, cost, latency, retries, query/result traces |
| **Evaluation** | Output regression only | Trajectory, tool-selection, search recall, citation precision, fault injection |
| **Safety** | Deterministic policy, L3 autonomy | Tool permissions, prompt-injection defense, SSRF protection, RBAC, audit |
| **UX** | Upload → poll → review | Agent console: plan, live steps, evidence graph, steer/dig deeper, approve actions |

---

## 4. Target architecture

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

The **control plane is agentic**. The **compute plane is deterministic**. The **policy
plane is non-negotiable**.

---

## 5. Design details

### 5.1 Supervisor and control plane

Replace the fixed graph with a supervisor that owns the loop:

```
plan → act → observe → reflect → re-plan → ... → stop
```

The supervisor should decide:

- what task to do next
- which specialist or tool to call
- whether evidence is sufficient
- whether to re-extract, re-research, re-score, or ask a human
- when to stop

Keep the LangGraph runtime; the change is **who chooses the edge**. A small deterministic
router can guard the supervisor (budget, permissions, policy), but it should not hardcode
the investigation sequence.

The typed state should include:

- goal and plan
- task status and dependencies
- evidence needs and acceptance criteria
- observations and tool results
- open questions, gaps, contradictions
- budget usage
- proposed actions and approvals

Use explicit contracts between agents (“agent as tool”), not free-form agent-to-agent
chat. That keeps the run auditable and prevents agents from silently overriding each other.

### 5.2 Tool registry and execution

Every tool should be registered with:

- name, description, JSON schema
- category: read-only / compute / write / external side effect
- permissions and autonomy level
- timeout, retries, rate limit, cost
- idempotency key
- audit record

Tool groups:

| Group | Examples |
|---|---|
| **Documents** | list documents, search pages, get page, get table, OCR page, extract section, compare documents |
| **Financial compute** | ratios, benchmarks, trends, scorecard, PD/LGD, covenant headroom, maturity wall, liquidity runway, stress test, peer comps |
| **Market data** | yfinance prices, fundamentals, FX |
| **Research** | web/news search, primary-source adapters, page reader, PDF reader, entity resolution |
| **Verification** | citation validator, quote matcher, numeric consistency, contradiction detector, source grader |
| **Internal** | policy lookup, question bank, prior cases, reviewer corrections, product/limit rules |
| **Workflow** | request documents, ask human, create task, notify, schedule monitoring, generate committee pack |

Execution needs timeouts, network allowlists, response-size caps, caching, circuit
breakers, and a sandbox for anything that writes.

### 5.3 Agentic document extraction

The four fixed extractors are a good specialization. Turn them into tools/skills under a
document agent that can:

1. **Classify** each document: audited financial statements, interim accounts, tax filing,
   bank statement, information memorandum, legal notice, rating report.
2. **Map** sections, tables, pages, periods, currencies, and units.
3. **Plan** which statements/tables to read and in what order.
4. **Extract** with page, table, and quote-level provenance.
5. **Validate** balance-sheet identity, cash-flow tie-out, subtotals, period continuity,
   unit/currency consistency, and cross-document consistency.
6. **Cross-check** against prior periods and yfinance; surface conflicts rather than
   silently choosing a value.
7. **Re-read / re-extract** when validation fails.
8. **Use OCR or table extraction** when the PDF is scanned or tabular.
9. **Request missing documents** through the human/action tool.

Current gap: `CASE_STUDY.md` already notes that extraction citations are not independently
verified. The target is a document verifier that proves the cited page supports the value.

### 5.4 Agentic research

#### 5.4.1 Question planner v2

Keep the mandatory question bank policy-owned and versioned. The model may add
case-specific questions, but it may never delete or downgrade a mandatory one.

Generate and **refresh** questions at every observation point:

- after document extraction
- after the first search pass
- after a contradiction
- after a sufficiency gap
- after a new document arrives
- after human feedback
- after comparing with a prior assessment

Planner inputs should include:

- company profile, group structure, jurisdiction, industry
- extracted financials, ratios, trends, benchmark gaps
- notes: going concern, litigation, guarantees, related parties, leases
- facility purpose, amount, tenor, repayment source, collateral
- current findings, evidence coverage, contradictions, source mix
- prior assessments, reviewer corrections, known gaps
- policy dimensions and scorecard factors

Each proposed question should carry:

- id, text, rationale
- decision factor or policy dimension it informs
- expected evidence type and source tier
- search strategy
- acceptance criteria
- parent/child relationship
- priority, weight, and information value
- status lifecycle: `open → in_progress → answered / partial / unanswerable / superseded`

Add a **question critic** that checks:

- materiality to a scorecard factor or policy dimension
- answerability from public/primary evidence
- duplication or near-duplication
- entity specificity (not generic)
- non-leading phrasing
- source feasibility
- coverage of the case’s actual risks

Add “unknown unknown” and falsification prompts:

- “What would a skeptical credit committee ask that we have not asked?”
- “What evidence would falsify the current risk view?”
- “What changed since the last assessment?”
- “What is the repayment source, and what could break it?”
- “Who are the UBOs, and are any PEPs or sanctioned?”
- “What is the customer/supplier concentration?”
- “Which covenants would fail under a 20% revenue decline?”

#### 5.4.2 Search broker

DuckDuckGo should be one backend, not the architecture. The search broker should:

1. **Compile queries** from a structured object:
   - entity: legal name, aliases, registration number, ticker
   - event: fraud / investigation / insolvency / sanction / etc.
   - source type: registry, regulator, exchange, court, press
   - jurisdiction, language, time range
   - operators: exact phrase, OR, `site:`, `filetype:pdf`, `intitle:`, negative namesake terms
2. **Resolve the entity first**: verified legal name, aliases, registration number, LEI,
   ticker, country, directors, UBOs, addresses, group companies, known namesakes.
3. **Federate sources**:
   - company registries (Companies House, MCA, SEC EDGAR, ASIC, …)
   - exchange filings (NSE/BSE, LSE, HKEX, SGX, …)
   - regulators and enforcement notices
   - court records / insolvency registers
   - sanctions and PEP lists (OFAC, EU, UN, World Bank debarment)
   - GLEIF for LEI and group structure
   - rating agencies and credit news
   - local-language press
4. **Triage results**: entity match, source tier, recency, relevance, novelty, language,
   snippet quality.
5. **Select pages with diversity constraints**: at least one primary source where possible,
   no more than N from one domain, no near-duplicates.
6. **Run a search critic**: zero results, low entity match, source monoculture, no primary
   source, stale results, or unanswered question → reformulate, translate, switch source,
   follow a citation, or declare unanswerable.
7. **Cache and deduplicate** by canonical URL and near-duplicate content.
8. **Record provenance** for every query, result, page read, and selection decision.

#### 5.4.3 Reader

The reader should handle:

- HTML and PDF text
- OCR fallback for scanned filings
- tables
- published date, author, section headings
- language detection and translation
- quote-span extraction around entity and risk terms
- paywall/login/cookie-wall detection
- prompt-injection sanitization before the text reaches the LLM

#### 5.4.4 Evidence graph and citation verification

Replace URL-level citations with a claim-and-quote evidence model:

- every claim has one or more quote spans
- every quote is checked against the fetched page text
- citations must match entity, date, and claim
- unsupported claims are rejected or downgraded
- contradictions are detected at claim level
- sufficiency is computed from verified evidence, not model self-report

Current gap: `_apply_analysis()` trusts the model’s `status: answered` if any allowed URL is
cited. The target is deterministic verification of the quote-claim relationship.

#### 5.4.5 Research critic and sufficiency v2

The research critic should ask:

- Did we cover every mandatory question?
- Did we add the case-specific questions the evidence now implies?
- Is each answer backed by a verified quote?
- Is the source mix primary enough?
- Are there unresolved contradictions?
- Is the evidence stale?
- Is the question actually answered, or just “answered” by the model?

The sufficiency score should be based on verified coverage, source quality, recency, and
contradiction state — not only the model’s declared status.

### 5.5 Deterministic compute plane

Keep the current deterministic engine, but expose its capabilities as tools the agent can
choose from:

- ratio computation
- sector benchmarking
- trend analysis
- scorecard / grade / band / PD / LGD / EL
- covenant headroom
- debt maturity wall
- liquidity runway
- stress scenarios
- peer comps
- FX normalization
- related-party and contingent-liability analysis
- collateral coverage
- repayment-source analysis

The agent decides which analyses are relevant to the case. The tools compute; the scorecard
and policy decide.

### 5.6 Memory

Upgrade `memory.py` into a multi-layer memory:

| Layer | Contents |
|---|---|
| **Working** | current plan, blackboard, evidence, open questions |
| **Episodic** | prior assessments, decisions, outcomes, reviewer actions |
| **Semantic** | borrower facts, group structure, sector knowledge, source reliability |
| **Procedural** | question bank, query playbooks, extraction patterns |

Write back after every human review:

- reviewer corrected a field → learn the correction pattern
- reviewer rejected a finding → lower that source/query strategy
- reviewer added a question → add to the case playbook
- outcome known → calibrate the risk view

Memory needs provenance, staleness handling, tenant isolation, and PII retention rules.

### 5.7 Actions and human-in-the-loop

Move from inert proposals to permissioned actions:

- create a document-request task
- send a request through the bank workflow
- schedule a re-run or monitoring check
- open a committee pack
- notify an analyst
- create a covenant monitor

Every action needs:

- permission check
- human approval where required
- idempotency
- audit trail
- cancel/rollback where possible

Never allow: disbursement, approval, limit change, hard-stop clearance, grade override.

Human-in-the-loop should be a first-class tool:

- `ask_human(question, context)`
- `request_documents(items, reason)`
- `approve_action(action_id)`
- durable interrupt/resume across processes

### 5.8 Durable state, audit, and replay

Replace `MemorySaver` with a Postgres checkpointer. Persist:

- plan and task state
- every tool call and observation
- every LLM prompt/response
- evidence, claims, quotes
- question lifecycle
- actions and approvals
- tokens, cost, latency

Then any run can be reconstructed and replayed. `raw_result` jsonb captures the final
snapshot; it is not a queryable execution history.

### 5.9 Observability and evaluation

Add:

- OpenTelemetry spans per node/tool/LLM call
- token and cost accounting
- query/result/page traces
- tool failure and retry metrics
- trajectory evaluation: did the agent choose sensible tools and stop correctly?
- search recall on a golden set of companies with known adverse events
- citation precision: does the quote support the claim?
- entity-disambiguation precision
- question quality and coverage
- human override rate
- cost per case
- fault injection: search down, LLM timeout, malformed JSON, missing docs,
  contradictory docs, prompt injection

`evaluation.py` today is an output regression harness; it does not evaluate agent behavior.

### 5.10 Security and safety

Web research introduces real risks:

- **Prompt injection** in fetched pages: treat page text as untrusted data, delimit it,
  never execute its instructions, sanitize, and consider a dual-LLM/quarantine pattern.
- **SSRF:** block private IPs, metadata endpoints, and redirects to internal hosts.
- **Rate limits / robots / ToS:** respect them.
- **PII:** redact before sending to the LLM where required.
- **Auth/RBAC:** `requested_by` is currently free text; actions and reviews need real
  identity.
- **Versioning:** version prompts, models, question banks, and tools; evaluate before rollout.
- **Kill switch and budgets:** per-case token, time, and tool-call caps.

### 5.11 Continuous operation

A pure-agentic credit system should not wait for an upload. Add event triggers:

- new annual/interim filing
- news or sanctions alert
- covenant test date
- rating change
- annual review due
- portfolio watchlist change

Then the agent can proactively re-assess, compare to the prior version, and alert.

### 5.12 API and agent console

Expose:

- plan and task status
- live tool calls and observations
- research questions and lifecycle
- evidence graph with quotes and source grades
- contradictions and gaps
- cost/latency
- steering actions: “dig deeper”, “add question”, “pin source”, “exclude source”
- request documents / approve action
- human review and resume
- streaming updates (SSE/WebSocket)

Planned endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/assessments/{id}/plan` | Current plan, tasks, and status |
| `GET` | `/assessments/{id}/trace` | Full tool/LLM execution trace |
| `GET` | `/assessments/{id}/evidence` | Claim-and-quote evidence graph |
| `POST` | `/assessments/{id}/steer` | Add a question, pin/exclude a source, request deeper research |
| `GET` | `/assessments/{id}/actions` | Proposed and executed actions |
| `POST` | `/assessments/{id}/actions/{action_id}/approve` | Approve a pending action |
| `GET` | `/assessments/{id}/stream` | Live progress stream |

---

## 6. Planned module layout

These modules do **not** exist yet. They are the target shape.

```
credit_risk/
├── agent/
│   ├── registry.py          # typed tool registry, permissions, budgets
│   ├── supervisor.py        # LLM planner/router + observe/reflect/re-plan loop
│   ├── plan.py              # AgentPlan, AgentTask, acceptance criteria
│   ├── state.py             # typed blackboard state
│   ├── budget.py            # token/time/tool budgets
│   └── tools/
│       ├── documents.py
│       ├── research.py
│       ├── analysis.py
│       ├── memory.py
│       ├── actions.py
│       └── human.py
├── documents/
│   ├── agent.py             # document triage / extraction planner
│   ├── classifier.py
│   ├── planner.py
│   ├── validators.py        # balance-sheet / cash-flow / period checks
│   └── reconcile.py         # cross-document and yfinance reconciliation
├── research/
│   ├── planner.py           # question planner v2
│   ├── question_critic.py
│   ├── search_broker.py
│   ├── query_planner.py
│   ├── reader.py            # HTML / PDF / OCR / tables
│   ├── evidence.py          # claim-and-quote evidence graph
│   ├── citation_verifier.py
│   ├── critic.py
│   └── adapters/
│       ├── ddg.py
│       ├── sec_edgar.py
│       ├── companies_house.py
│       ├── gleif.py
│       ├── sanctions.py
│       └── exchange.py
├── memory/
│   ├── store.py
│   └── retrieval.py
├── actions/
│   ├── executor.py
│   └── permissions.py
└── orchestration/
    └── supervisor_graph.py  # dynamic supervisor graph, durable checkpointer
```

---

## 7. Roadmap

### Phase 0 — Foundations

- `agent/` package: `ToolRegistry`, `AgentPlan`, `AgentTask`, `ToolCall`, `Budget`, `EventLog`
- Postgres checkpointer + durable run state
- tracing, token/cost accounting
- fake-tool test harness

**Done when:** every tool call is audited, and a killed run can resume.

### Phase 1 — Agentic research and search

- question planner v2: iterative, critique, prioritize, add/retire
- search broker: query compiler, entity resolution, DDG adapter + 2–3 primary-source
  adapters, dedupe, triage
- reader: HTML/PDF/OCR, quote spans
- evidence graph + citation verifier
- research critic + sufficiency v2
- golden-set search evaluation

**Done when:** the agent finds known adverse events on a benchmark set, adds new questions
from findings, and no claim is accepted without a verified quote.

### Phase 2 — Agentic document and analysis

- document classifier/planner
- extraction verifier, re-extraction, OCR/table fallback
- cross-document and yfinance reconciliation
- missing-document requests
- analysis tools: covenant headroom, maturity wall, liquidity runway, stress, peer comps

**Done when:** extraction is self-validating and the agent chooses case-relevant analyses.

### Phase 3 — Supervisor, memory, actions

- LLM supervisor with plan/re-plan
- memory v2 with reviewer-correction learning
- action executor with permissions and approvals
- human-in-the-loop tools

**Done when:** no fixed sequence determines the next step, and safe actions execute with
audit.

### Phase 4 — Continuous and production

- event triggers / scheduler / watchlist
- agent console and streaming API
- fault injection, security hardening, RBAC
- evaluation dashboard and release gates

**Done when:** the agent can run proactively, recover from failures, and pass
trajectory-level evaluation.

---

## 8. Definition of done

- [ ] Agent builds and updates its own plan; no hardcoded next step.
- [ ] Agent chooses tools, sources, and questions; adds questions from evidence.
- [ ] Agent reads primary sources, resolves entities, and verifies quotes.
- [ ] Agent detects gaps/contradictions and loops until a deterministic gate passes.
- [ ] Every decision-bearing number comes from a deterministic tool.
- [ ] Agent cannot override grade, hard stops, limits, or policy.
- [ ] Agent uses memory and learns from reviewer corrections.
- [ ] Agent executes safe actions with permissions and approvals.
- [ ] Every step is durable, traceable, replayable, and cost-visible.
- [ ] Golden-set and fault-injection evaluations pass.
- [ ] Prompt-injection, SSRF, RBAC, and audit controls are in place.
- [ ] Agent can run continuously from events, not just uploads.

---

## 9. Guardrails — what not to do

- Do not let the LLM compute ratios or set the grade.
- Do not let it delete mandatory questions.
- Do not let it self-certify sufficiency.
- Do not give it unrestricted web or action access.
- Do not build “multi-agent” chatter without typed contracts.
- Do not call a fixed graph “agentic” just because it has conditional edges.

The current `CASE_STUDY.md` and `DOCUMENTATION.md` already flag several gaps that this
roadmap absorbs: extraction citation verification, idempotency, auth, and per-call
observability.

---

## 10. Tracking

Use this checklist when implementing:

- [ ] Phase 0 complete
- [ ] Phase 1 complete
- [ ] Phase 2 complete
- [ ] Phase 3 complete
- [ ] Phase 4 complete
- [ ] README and DOCUMENTATION updated from “target” to “built” for each shipped phase
- [ ] `CASE_STUDY.md`, `NEW_CASE_STUDY.md`, and `REQUIREMENTS.md` reconciled with the
      implementation
