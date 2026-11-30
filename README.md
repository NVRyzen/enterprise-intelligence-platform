# Enterprise Intelligence Platform

**Multi-Agent RAG & Knowledge Automation**

A multi-tenant, agentic RAG platform that answers questions over unstructured documents,
relational analytics data and enterprise tools. It is built for the requirements that
production deployments actually have: tenant isolation, document-level access control,
verifiable citations, human approval for sensitive actions, auditability and cost control.

Built with **LangGraph**, **FastAPI**, **MCP**, **fastembed** and **SQLAlchemy**. The LLM provider is pluggable: **OpenAI** (GPT-5 family) or **Claude** (Anthropic SDK), set with `EIP_LLM_PROVIDER`.

---

## Architecture

```mermaid
flowchart TD
    U[Client / UI] -->|OAuth2 password → JWT| API[FastAPI]
    EXT[External AI clients<br/>Claude Desktop, agents] -->|MCP + Bearer JWT| MCP[MCP Server]

    API --> QS[QueryService<br/>semantic cache · cost ledger · audit]
    QS --> G

    subgraph G[LangGraph supervisor graph]
        IG[input_guard<br/>prompt-injection scan] --> SUP[supervisor<br/>plan + permission filter]
        SUP -->|Send, parallel| RA[retrieval agent]
        SUP -->|Send, parallel| SA[SQL agent]
        SUP -->|Send, parallel| RS[research agent<br/>dynamic tool calling]
        RA --> AG[action_gate<br/>HITL interrupt]
        SA --> AG
        RS --> AG
        AG --> SY[synthesize<br/>routed model tier]
        SY --> VE[verify<br/>citations + faithfulness]
        VE -->|fail, retry w/ feedback| SY
        VE -->|still failing| AR[answer_review<br/>HITL interrupt]
        VE --> FI[finalize<br/>output guardrails]
        AR --> FI
    end

    RA --> RET[Retriever]
    RET --> IDX[(Per-tenant hybrid index<br/>dense + BM25, ABAC pre-filter)]
    RET --> RR[Cross-encoder reranker]
    SA --> ADB[(Per-tenant analytics DB<br/>read-only)]
    RS --> REG[Permission-aware Tool Registry]
    MCP --> REG
    REG --> ADB
    REG --> RET
    REG --> XMCP[External MCP servers]

    API --> ING[Async ingestion workers]
    ING --> DB[(SQL DB: documents, encrypted chunks,<br/>hash-chained audit log, usage, approvals)]
    ING --> IDX
```

### Request flow

1. **Auth.** `POST /auth/token` issues a JWT that carries the tenant, roles, department and clearance.
2. **Semantic cache.** A cached answer is reused only for the same tenant, the same *access fingerprint*, and the same corpus version.
3. **Input guard.** Direct prompt-injection attempts are blocked before any model call.
4. **Supervisor.** A fast model plans which agents are needed. Agents the caller isn't entitled to are removed, and the selected agents run in parallel through LangGraph `Send`.
5. **Agents.**
   - The **retrieval agent** runs hybrid search: query rewriting, dense + BM25, RRF fusion, then cross-encoder reranking.
   - The **SQL agent** turns the question into validated, read-only SQL.
   - The **research agent** runs a Claude tool-use loop over the caller's permitted tools, including external MCP tools and web search.
6. **Action gate.** Sensitive actions, such as SQL touching `salaries`, pause the graph with a LangGraph `interrupt` until a *different* user with `approvals:review` approves.
7. **Synthesis.** The model tier is picked by the router. Every factual sentence must carry `[n]` citations with verbatim quotes.
8. **Verification.** Citations are checked mechanically (source exists, quote present, marker used). An LLM judge then scores faithfulness claim by claim. A failing answer is regenerated with the reviewer's feedback on a stronger tier. If it still fails, it goes to human review.
9. **Finalize.** Output guardrails redact PII unless the caller has `pii:view`, the answer is cached, and costs and audit records are persisted.

---

## Feature map

| Capability | Where |
|---|---|
| Semantic chunking (heading-aware, embedding-distance breakpoints) | `src/eip/ingestion/chunking.py` |
| Hybrid search (BM25 + dense), RRF fusion, metadata filters | `src/eip/retrieval/index.py`, `bm25.py` |
| Query rewriting / multi-query expansion | `src/eip/retrieval/rewrite.py` |
| Cross-encoder reranking | `src/eip/retrieval/rerank.py` |
| Supervisor multi-agent graph (parallel fan-out, conditional routing, retry loop) | `src/eip/agents/graph.py` |
| Retrieval / SQL / research / verification agents | `src/eip/agents/*.py` |
| MCP server (JWT-authenticated, permission-aware tools) | `src/eip/mcp_integration/server.py` |
| Dynamic tool calling + external MCP server discovery | `src/eip/mcp_integration/registry.py` |
| OAuth2 / JWT, RBAC, ABAC, document-level ACL | `src/eip/security/` |
| Tenant isolation (per-tenant index + per-tenant analytics DB) | `retrieval/index.py`, `agents/sql_guard.py` |
| PII detection & redaction (ingest + output) | `src/eip/security/pii.py`, `guardrails/output.py` |
| Prompt-injection protection (direct + indirect) | `src/eip/security/injection.py` |
| Field-level encryption at rest with key rotation | `src/eip/security/crypto.py` |
| Document lifecycle, versioning, retention | `src/eip/governance/lifecycle.py` |
| Tamper-evident (hash-chained) audit log | `src/eip/governance/audit.py` |
| Citation validation & hallucination detection | `src/eip/guardrails/` |
| Human-in-the-loop approvals (with separation of duties) | `agents/graph.py`, `services.py` |
| Semantic caching (permission-aware) | `src/eip/cache/semantic_cache.py` |
| Intelligent model routing | `src/eip/llm/router.py` |
| Token-level cost monitoring | `src/eip/observability/costs.py`, `GET /admin/usage` |
| Distributed tracing (OpenTelemetry) | `src/eip/observability/tracing.py` |
| Automated RAG evaluation | `src/eip/evaluation/` |

---

## Quick start

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or pip). Docker is optional.

```bash
make install           # create .venv and install dependencies
make env               # create .env with generated JWT secret + encryption key
#   then set EIP_LLM_PROVIDER=openai + OPENAI_API_KEY (or anthropic + ANTHROPIC_API_KEY)
make seed              # demo tenants, users, documents, analytics DBs
make run               # web app at http://localhost:8000 (API docs at /docs)
```

The first run downloads the local embedding and reranker models (~150 MB) through fastembed.

### Demo users

All demo users share the password `ChangeMe!123` (demo only).

| User | Tenant | Roles | Department | Clearance |
|---|---|---|---|---|
| alice | acme | admin | engineering | restricted |
| bob | acme | analyst | finance | confidential |
| carol | acme | viewer | engineering | internal |
| dave | acme | compliance | legal | restricted |
| erin | acme | editor, analyst | hr | confidential |
| zara | globex | admin | operations | restricted |

### Web app

Open **http://localhost:8000** and pick a demo account on the login screen. The app has four tabs:
- **Chat:** answers with clickable citations, verification and cost badges, and an inspector panel showing sources, agents, SQL, verification details and cost.
- **Documents:** upload (async ingestion with live status), archive, restore and delete.
- **Approvals:** the human-in-the-loop queue for reviewers, with separation of duties enforced.
- **Usage:** spend by model and purpose, plus cache hits.

Tabs appear according to the user's permissions. The app is plain HTML/CSS/JS in `src/eip/web/`, with no build step.

### Try it from the command line

```bash
TOKEN=$(curl -s -X POST localhost:8000/auth/token -d "username=bob&password=ChangeMe!123" | jq -r .access_token)

# Document Q&A with citations
curl -s localhost:8000/query -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query": "What is the hotel limit in London and who approves business class?"}' | jq

# Parallel retrieval + SQL agents
curl -s localhost:8000/query -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query": "Compare Q3 revenue by region in the database with what the board report says"}' | jq

# Upload a document (async ingestion → poll GET /documents/{id})
curl -s localhost:8000/documents -H "Authorization: Bearer $TOKEN" \
  -F file=@policy.pdf -F classification=internal -F tags=policy
```

**Human-in-the-loop.** Log in as `alice` and ask *"What is the average salary by department?"*. The response is `pending_approval`. Then log in as `dave` and run `GET /approvals` followed by `POST /approvals/{id}/decision {"approved": true}`. The graph resumes from its checkpoint and returns the answer.

### API overview

| Method | Path | Permission |
|---|---|---|
| POST | `/auth/token`, GET `/auth/me` | — |
| POST/GET | `/documents`, `/documents/{id}` | `documents:write` / `documents:read` |
| POST | `/documents/{id}/archive`, `/restore`; DELETE `/documents/{id}` | owner/admin |
| POST | `/query`; GET `/query/{request_id}` | `query` |
| GET/POST | `/approvals`, `/approvals/{id}/decision` | `approvals:review` |
| GET | `/admin/audit`, `/admin/audit/verify` | `audit:read` |
| GET | `/admin/usage` (token + cost breakdown, cache hit rate) | `usage:read` |
| POST | `/admin/retention/run` | `admin` |
| GET | `/admin/tools`, `/health` | — |

### MCP server

```bash
make mcp     # streamable HTTP on :8001, expects "Authorization: Bearer <platform JWT>"
# or stdio for desktop clients:
EIP_MCP_TOKEN=<jwt> .venv/bin/eip-mcp
```

Tools: `search_knowledge_base`, `describe_analytics_schema`, `run_analytics_sql`, `list_documents`. Each tool runs as the authenticated user, is permission-checked and audited, and its output is wrapped as untrusted content.

To give the research agent tools from other MCP servers, set `EIP_MCP_SERVERS_CONFIG=./mcp_servers.json`:

```json
{"servers": [
  {"name": "crm", "url": "http://crm-mcp:8080/mcp", "permission": "tools:external"},
  {"name": "files", "command": "npx", "args": ["-y", "some-mcp-server"], "permission": "tools:external", "requires_approval": true}
]}
```

### Docker

```bash
make env && docker compose up --build
docker compose run --rm api eip-seed
```

This runs Postgres, the API, the MCP server and Jaeger. Traces are at http://localhost:16686.

### Deploy to Render (free)

`render.yaml` defines a **free** web service (Docker) and a **free** Postgres database.

1. Push this repo to GitHub.
2. In the [Render dashboard](https://dashboard.render.com), choose **New → Blueprint** and select the repo.
3. When prompted, paste your `OPENAI_API_KEY`. Render generates the JWT secret and the encryption key itself.
4. Click **Apply**. The first build takes a few minutes. Demo users and documents are seeded automatically on startup.

The free plan has some limits:
- **Memory.** The plan has 512 MB of RAM, so the blueprint keeps the embedding model but turns off the cross-encoder reranker (measured Recall@1 0.97 vs 1.00) and embeds in small batches. The measured peak is about 350 MB.
- **Sleep.** The service sleeps after 15 minutes idle. The first request after that takes about a minute.
- **Restarts.** Pending approvals and the semantic cache live in memory, so they reset on restart.
- **Database expiry.** Render deletes free Postgres databases after 30 days. Recreate it from the dashboard, and the app re-seeds itself.
- **LLM spend.** Each user gets 20 questions per UTC day (`EIP_DAILY_QUERY_LIMIT_PER_USER`). The demo accounts are shared, so this also caps total daily spend. Also set a monthly budget in your OpenAI account.

---

## Models and cost controls

Set `EIP_LLM_PROVIDER=openai` or `anthropic`. Both implement the same interface (`llm/client.py`):
- structured outputs
- plain text
- a tool-calling loop (parallel calls, strict schemas for built-in tools)

| Tier | OpenAI default | Claude default | Used for |
|---|---|---|---|
| primary | `gpt-5` | `claude-opus-5-5` | complex, multi-source synthesis; retries after failed verification |
| balanced | `gpt-5-mini` | `claude-sonnet-5-5` | standard synthesis, SQL generation, research loop, faithfulness judge |
| fast | `gpt-5-nano` | `claude-haiku-5-5` | query rewriting, planning |

To change models, use `EIP_OPENAI_MODEL_*` / `EIP_MODEL_*`. For a model not listed in `llm/pricing.py`, set its price with `EIP_MODEL_PRICES='{"gpt-5.5": [input, output, cached_input]}'` (USD per 1M tokens); otherwise cost reports use a conservative default.

- **Routing.** `llm/router.py` scores each request (number of agents, number of sources, query complexity, retry) and uses the cheapest tier that fits.
- **Semantic cache.** Repeated or paraphrased questions skip the whole pipeline. A hit costs nothing and is recorded as `semantic_cache_hit` in usage.
- **Prompt caching.**
  - OpenAI caches prompts automatically, and a stable `prompt_cache_key` is sent per purpose.
  - Claude gets `cache_control` on stable system prompts.
  - Cached tokens are priced separately in the cost ledger.
- **Claude-only features.**
  - Server-side refusal fallbacks are enabled on Opus 5.5 / Sonnet 5.5 (`EIP_LLM_ENABLE_FALLBACKS`).
- **Web search.** The research agent can search the web with either provider (`EIP_RESEARCH_WEB_SEARCH_ENABLED=true`, optional `EIP_RESEARCH_WEB_ALLOWED_DOMAINS='["sec.gov","reuters.com"]'`). Only roles with `research:web` can use it.
  - Claude uses its built-in web search tool, and citations include the quoted page text.
  - OpenAI uses the Responses API's hosted `web_search` alongside our function tools, which still run locally with permission checks. Calls are stateless (`store=false`). OpenAI returns URLs plus the model's own cited statements rather than page text, so these sources are labelled `Web:` / `excerpt: model_summary` in the answer. Each search is added to the cost ledger at `EIP_OPENAI_WEB_SEARCH_COST_PER_CALL` (default $0.01; check current OpenAI pricing).
- **Cost reporting.** Every response includes a `cost` block, and `GET /admin/usage` aggregates by model and purpose.

**Live example (OpenAI provider).** A single-document question costs about $0.0025 (`gpt-5-nano` planning + `gpt-5-mini` synthesis and judging). A multi-agent question combining documents and SQL that routes to `gpt-5` costs about $0.09. A semantic-cache hit costs $0. A web-research question cost about $0.06 (3 searches included).

---

## Evaluation

```bash
make eval         # retrieval: Recall@k, MRR, nDCG@k (no LLM calls)
make eval-e2e     # full graph with the configured LLM: citation accuracy, faithfulness, verified rate, cost/query
.venv/bin/python -m eip.evaluation.run_eval --mode retrieval --no-rerank --dense-only   # ablations
```

A retrieved chunk counts as relevant only if it comes from the right document *and* contains the expected evidence span. Results are written to `data/eval/results/`.

**Measured retrieval results** on the bundled dataset (30 questions, 7 sample documents, ~35 chunks):

| Configuration | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Hybrid + cross-encoder rerank (default) | 1.00 | 1.00 | 1.00 |
| Hybrid, no rerank | 0.97 | 1.00 | 0.98 |
| Dense only, no rerank | 0.93 | 0.97 | 0.94 |
| Hash embedder (no ML model), no rerank | 0.80 | 0.97 | 0.88 |

> The bundled corpus is intentionally small so the project runs out of the box; at this
> size the full pipeline saturates. To get meaningful numbers for your own deployment,
> add your documents to `data/sample_docs/` and questions to `data/eval/retrieval_eval.jsonl`.
> Citation accuracy and faithfulness come from `make eval-e2e`, which calls the configured LLM.

---

## Development

```bash
make test     # 64 tests, fully offline (fake LLM, mocked provider HTTP, hash embedder)
make lint
```

The tests cover:
- RBAC/ABAC and tenant isolation
- JWT tampering
- SQL injection and DDL rejection, and the read-only enforcement
- PII redaction at ingest and at output
- indirect prompt-injection filtering
- semantic chunking
- the document lifecycle
- audit-chain tamper detection
- parallel agents
- HITL approve/reject, including separation of duties
- the verification retry → human review path
- semantic cache isolation and invalidation
- the HTTP API
- the MCP server (over an in-memory MCP client)
- OpenAI request building, Responses API tool loop with web search, and pricing (mocked HTTP)

### Project layout

```
src/eip/
  agents/          LangGraph graph, planner, retrieval/SQL/research agents, synthesis + verification
  api/             FastAPI routes and auth dependencies
  cache/           permission-aware semantic cache
  evaluation/      metrics + eval runner
  governance/      audit log (hash chain), document lifecycle & retention
  guardrails/      citation validation, hallucination detection, output filtering
  ingestion/       loaders (pdf/html/md/csv/json), semantic chunking, async pipeline
  llm/             provider interface, Claude + OpenAI clients, router, pricing
  mcp_integration/ MCP server, tool registry, built-in tools, external MCP discovery
  observability/   OpenTelemetry tracing, cost ledger
  retrieval/       embeddings, BM25, hybrid index, rewriting, reranking, retriever
  security/        JWT auth, RBAC, ABAC, PII, injection defense, encryption
  storage/         SQLAlchemy models and DB session
```

### Production notes

- **Search index.** The index is an in-process cache rebuilt from encrypted chunks at startup, and each process (API, MCP server) holds its own copy. For multi-replica deployments or large corpora, implement `TenantIndex.search` over pgvector, OpenSearch or Qdrant.
- **Checkpointer.** HITL checkpoints use LangGraph's `InMemorySaver`. Use `langgraph-checkpoint-postgres` so pending approvals survive restarts.
- **Analytics databases.** These are per-tenant SQLite files opened read-only. For a warehouse, connect with a read-only role per tenant and keep `validate_sql` in front of it.
- **PII detection.** Detection is regex + checksum based. Swap `security/pii.py` for Presidio or a cloud DLP service for broader coverage.
