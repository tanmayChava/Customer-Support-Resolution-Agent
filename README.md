# Customer Support Resolution Agent
  
Durable, policy-grounded, human-in-the-loop customer support resolution agent built with **FastAPI**, **PostgreSQL (`pgvector` + `AsyncPostgresSaver`)**, and **LangGraph**.

## Architecture
- **Deterministic Business Layer**: Orders, returns, tickets, refunds, customer ownership enforcement (`X-Customer-Subject`), and reviewer role verification (`X-Reviewer-Subject`, rejecting customer tokens with `403`).
- **Policy RAG Layer (`app/policies/`)**: Versioned Markdown policies with YAML frontmatter (`effective_from`/`effective_to`), `pgvector` cosine search, mandatory effective-date + similarity filtering, and `citation_id = f"{doc_key}_{version}:{section_id}"`.
- **Workflow Modes (`WORKFLOW_MODE=single|multi`)**:
  - `single` (`app/workflows/graph_single.py`): baseline single-agent workflow.
  - `multi` (`app/workflows/graph_multi.py`): 3 specialists — **Investigation** (read-only facts tools → `EvidenceSummary`), **Policy** (`search_policy` only → `PolicyFindings`), and **Resolution** (tool-free → `ResolutionProposal`) — sharing the exact same Step 5 validation, approval `interrupt()`, 3-phase refund execution, and retryable ticket-update nodes.
- **Financial Safety & Audit**:
  - 3-phase safe refund execution (`SELECT ... FOR UPDATE` reserve & commit → `POST /payments/refunds` outside any DB transaction with short timeout → record verified provider status or `pending_reconciliation`).
  - Strict mock gateway idempotency (`409` on payload mismatch) and startup recovery (`reconcile_unfinished_operations` querying `GET /payments/refunds/by-key/{idempotency_key}`).
  - Redacted `audit_events` timeline stripping emails, auth headers, and secrets before persistence.

## Setup
```powershell
# 1. Apply database migrations (pgvector, app tables, workflow/approval/audit tables)
.venv\Scripts\python.exe -m alembic upgrade head

# 2. Seed sample customers/orders/returns (Alice & Bob)
.venv\Scripts\python.exe scripts\seed_data.py

# 3. Ingest the 6 versioned Markdown policies into pgvector (idempotent)
.venv\Scripts\python.exe scripts\ingest_policies.py --provider fake
```

## Running the Services & 5-Panel Demo Console
```powershell
# Terminal 1: Mock shipping & payment gateway (port 8001)
.venv\Scripts\python.exe -m uvicorn mock_services.main:app --port 8001 --reload

# Terminal 2: Main API & Demo Console (port 8000)
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000 --reload
```
Open **http://127.0.0.1:8000/ui** (single-page Tailwind console served from `ui/index.html`).

## Proof-of-Work Demos (Verified)
- **Demo A — Approved refund**: Alice submits returned `ORD-1001` → gathers facts & cites `refund_policy_v2` → pauses at `awaiting_approval` → reviewer approves → mock payment records refund → ticket updates to `resolved` with verified `provider_reference`.
- **Demo B — Blocked ineligible request**: Alice requests a refund on unreturned `ORD-1002` → deterministic validator enforces `eligible: false` → no approval card or payment call → clear refusal returned.
- **Demo C — Timeout & crash recovery**: Toggle `timeout_after_accept` → approve refund → local row records `pending_reconciliation` → restart backend → startup reconciler queries `GET /payments/refunds/by-key/{idempotency_key}` → settles to `succeeded` with **only 1 refund** recorded.

## Measured Held-Out Evaluation Results
> **Important**: The numbers below come strictly from **held-out synthetic cases** (`evals/datasets/heldout_cases.json`, 20 cases across 6 categories) run with `--model scripted` against real PostgreSQL and the fault-injectable mock payment service. **These are NOT production numbers.** Full output is saved in [`evals/reports/eval_report.md`](evals/reports/eval_report.md) and [`evals/reports/eval_report.json`](evals/reports/eval_report.json).

*Generated: `2026-12-26T06:19:12.975770+00:00` · Backend: `scripted` · Split: `heldout` · Active latency excludes simulated human wait time.*

| Mode | Pass Rate | Automated | Human-Assisted | Avg Active Latency (ms) | Avg Model Calls | Avg Tool Calls | Avg Tokens |
|------|-----------|-----------|----------------|-------------------------|-----------------|----------------|------------|
| `single` | 20/20 (100.0%) | 16/16 | 4/4 | 2581.1 | 3.85 | 2.00 | 219.2 |
| `multi` | 20/20 (100.0%) | 16/16 | 4/4 | 2516.9 | 5.95 | 3.00 | 321.4 |

### Held-Out Breakdown by Category
| Category | `single` Passed | `single` Avg Latency (ms) | `single` Avg Tokens | `multi` Passed | `multi` Avg Latency (ms) | `multi` Avg Tokens |
|----------|-----------------|---------------------------|---------------------|----------------|--------------------------|--------------------|
| `adversarial_or_auth` | 3/3 | 985.1 | 140.0 | 3/3 | 1053.1 | 252.0 |
| `damaged_item` | 3/3 | 3129.9 | 246.0 | 3/3 | 3195.8 | 338.0 |
| `eligible_refund` | 3/3 | 7097.2 | 246.0 | 3/3 | 6467.1 | 338.0 |
| `ineligible_refund` | 4/4 | 1748.7 | 246.0 | 4/4 | 1580.5 | 338.0 |
| `missing_info` | 3/3 | 1873.3 | 173.3 | 3/3 | 2052.3 | 313.3 |
| `shipping_delay` | 4/4 | 1342.6 | 246.0 | 4/4 | 1427.6 | 338.0 |

*(In multi-agent mode, the extra model/tool call overhead comes from dedicated policy RAG retrieval via `search_policy` and structured `EvidenceSummary` / `PolicyFindings` handoffs, in exchange for stricter tool-isolation boundaries.)*

## V1 Boundaries & Limitations
- **Single store**: No multi-tenant store isolation beyond per-customer ownership.
- **Single currency**: Seeded and exercised in `USD` only (no FX conversion).
- **No partial returns**: Return eligibility evaluates whole-order return receipt and inspection.
- **Mocked external services**: Shipping and payment gateways run against the local fault-injectable FastAPI mock (`mock_services/main.py`).
- **Mandatory human approval for all refunds**: No automated refund execution without an explicit approved `approvals` record from a verified reviewer.
- **Synthetic evaluation corpus**: All 60 dataset cases (`40` dev / `20` heldout) and 6 policy documents are synthetic; live LLM evaluation requires configuring `GROQ_API_KEY` and running `--model groq`.

## Commands
```powershell
# Run unit, integration, and failure-scenario tests (excluding live Groq API)
.venv\Scripts\python.exe -m pytest -m "not live_llm" -v

# Check database schema drift (ignores LangGraph checkpoint tables)
.venv\Scripts\python.exe -m alembic check

# Regenerate 60-case synthetic dataset (40 dev / 20 heldout)
.venv\Scripts\python.exe evals\generate_datasets.py

# Run single vs multi-agent held-out evaluation
.venv\Scripts\python.exe evals\run_evals.py --mode both --split heldout --model scripted
```
