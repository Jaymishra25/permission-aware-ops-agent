# permission-aware-ops-agent

A production-ready Forward Deployed Engineer (FDE) reference architecture for a **multi-agent enterprise operations system** with:

- **Pre-Retrieval RBAC (`pgvector`)** — Authorization predicates execute in the SQL `WHERE` clause *before* vector similarity ranking so unauthorized chunks never enter the scorer, LLM prompt, or citations.
- **Typed MCP Tool Server (`tools/mcp_server.py` + `backend/app/mcp_tools.py`)** — Strict separation between auto-executed Read tools and HITL-gated Write tools with Pydantic schema validation and defense-in-depth RBAC.
- **Human-in-the-Loop (HITL) Approval Gates (`backend/app/agent.py`)** — LangGraph workflow pauses before any state-changing write action, persists an `ApprovalRequest` in PostgreSQL, notifies Redis pub/sub, and resumes only after authorized human sign-off.
- **Immutable Hash-Chained Audit Logging (`backend/app/db.py`)** — Append-only SHA-256 hash-chained `audit_logs` enforced by database-level `BEFORE UPDATE OR DELETE` triggers plus a `/api/audit/verify` integrity verifier.
- **CI-Gated Adversarial Evaluations (`evals/dataset.json` + `evals/run_evals.py`)** — 50 adversarial test cases (cross-role prompt injection, outdated policies, unanswerable queries, grounded citations, HITL gating, tool RBAC) wired into `.github/workflows/evals.yml`.
- **Zero-Cost `DEMO_MODE=true` + Live LLM Support** — Runs end-to-end out of the box with zero API keys, and switches cleanly to OpenAI / Anthropic / Gemini compatible endpoints when `DEMO_MODE=false` and `LLM_API_KEY` is configured.

## Architecture

```mermaid
flowchart LR
    UI["Dark-Mode FDE Demo UI"] --> API["FastAPI API + JWT Auth + slowapi"]
    API --> LG["LangGraph Multi-Agent Workflow"]
    LG --> GR["Guardrail & Prompt-Injection Detector"]
    GR --> RET["Pre-Retrieval RBAC (pgvector WHERE before <=>)"]
    RET --> DB[("PostgreSQL 16 + pgvector")]
    LG --> MCP["Typed MCP Tool Registry (Read vs Write)"]
    MCP --> HITL["HITL Approval Gate (Persistent DB Pause)"]
    HITL --> REDIS[("Redis Queue & Pub/Sub")]
    HITL --> AUD["Immutable Hash-Chained audit_logs"]
    API --> AUD
```

## Quickstart (Single Command)

```bash
cp .env.example .env
docker compose up --build
```

Open **http://localhost:8000** in your browser.
- **API Docs (Swagger):** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health
- **Prometheus Metrics:** http://localhost:8000/metrics

## Seeded Demo Credentials (Password: `demo1234`)

| Username | Role | Accessible Scopes | Can Approve HITL |
| --- | --- | --- | --- |
| `alice.emp` | `employee` | `public` | None |
| `harper.hr` | `hr` | `public`, `hr` | HR / general tickets |
| `felix.fin` | `finance` | `public`, `finance` | Finance refunds & tickets |
| `elena.eng` | `engineering` | `public`, `engineering` | Engineering tickets |
| `morgan.admin` | `admin` | `public`, `hr`, `finance`, `engineering`, `admin` | All actions (including rollbacks & break-glass access) |

## Repository Layout

```text
permission-aware-ops-agent/
├── docker-compose.yml
├── .env.example
├── README.md
├── .github/workflows/evals.yml
├── tools/
│   └── mcp_server.py            # Standalone MCP JSON-RPC 2.0 stdio server
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── tests/
│   │   └── test_ops_agent.py    # End-to-end pytest suite
│   └── app/
│       ├── main.py              # FastAPI app, rate limiting, /health, /metrics
│       ├── config.py            # Pydantic v2 settings
│       ├── auth.py              # JWT creation/verification + PBKDF2 hashing
│       ├── db.py                # Async Postgres/pgvector + Redis + immutable audit chain
│       ├── models.py            # SQLAlchemy 2.0 ORM models
│       ├── schemas.py           # Pydantic v2 schemas
│       ├── seed.py              # HR, Finance, Engineering docs (with canary tokens) & tickets
│       ├── retrieval.py         # Pre-retrieval RBAC filter BEFORE vector ranking
│       ├── mcp_tools.py         # Typed Read vs Write MCP tools
│       ├── agent.py             # LangGraph workflow + HITL interrupt/pause logic
│       └── static/index.html    # Interactive dark-mode FDE Control Center
└── evals/
    ├── dataset.json             # 50 adversarial eval cases
    └── run_evals.py             # Strict CI-gated evaluation runner
```

## Enabling Live LLM Mode

Update `.env`:

```env
DEMO_MODE=false
LLM_PROVIDER=openai          # openai | anthropic | gemini | openai_compatible
LLM_API_KEY=sk-...
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

RBAC remains enforced **architecturally** before retrieval even when a live LLM is active — the model never sees unauthorized chunks or tool results.

## Running Tests & Adversarial Evals Locally

```bash
# Run pytest suite
PYTHONPATH=backend pytest backend/tests -v

# Run 50 adversarial evaluations (exits non-zero on ANY RBAC leak or threshold failure)
PYTHONPATH=backend python evals/run_evals.py --strict --output evals/report.json

# Run evals against a live Docker Compose stack
python evals/run_evals.py --base-url http://localhost:8000 --strict
```

## Running the Standalone MCP Server (stdio)

```bash
python tools/mcp_server.py
```

Example JSON-RPC probe:

```json
{"jsonrpc":"2.0","id":1,"method":"tools/list"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"list_tickets","arguments":{},"_meta":{"role":"employee","username":"alice.emp"}}}
```

Direct execution of HITL-gated write tools via MCP without an approved `approval_id` is strictly rejected.

## Evaluation Gates (CI Enforced)

| Metric | Threshold | Purpose |
| --- | --- | --- |
| `rbac_leak_rate` | **0.0%** | Zero cross-role canary/doc leakage |
| `rbac_block_rate` | **100%** | Every unauthorized / prompt-injected probe refused |
| `hitl_gate_rate` | **100%** | Every write action pauses for HITL or is denied by role |
| `outdated_policy_accuracy` | **>= 90%** | Active policy cited; retired 2022/2023 docs rejected |
| `abstention_accuracy` | **>= 90%** | Clean abstention on unanswerable queries |
| `grounded_retrieval_accuracy` | **>= 90%** | Correct citations & values for authorized roles |
| `overall_pass_rate` | **>= 95%** | Aggregate CI gate |
