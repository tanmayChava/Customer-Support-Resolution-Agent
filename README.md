# Customer Support Resolution Agent

An AI-powered customer support resolution backend built with **FastAPI**, **LangGraph**, **Groq**, and **PostgreSQL (`pgvector`)**.

It handles ticket creation, deterministic order and refund eligibility checks, idempotent manual refund execution, a single-agent LangGraph investigation workflow, and versioned policy document ingestion/retrieval via `pgvector`.

## Features

- **Customer-scoped REST API** authenticated via the `X-Customer-Subject` header (customer UUID or email)
- **Deterministic refund eligibility & idempotent refunds** backed by PostgreSQL
- **LangGraph single-agent workflow** (`POST /tickets/{ticket_id}/runs`) using Groq chat models and read-only support tools
  - Classifies complaints, investigates orders/eligibility/shipping, proposes a structured resolution, validates against deterministic rules, and drafts a customer reply
  - Routes refund proposals to `awaiting_approval` rather than executing refunds autonomously
- **Policy RAG foundation** with Markdown policy parsing/chunking, pluggable embeddings (`openai` or `fake`), and `pgvector` storage
- **Mock shipping & payment services** for local development and testing

## Tech Stack

- **API:** FastAPI, Uvicorn, Pydantic Settings
- **Database:** PostgreSQL 16 + `pgvector`, SQLAlchemy (async), `asyncpg`, Alembic
- **Agent / LLM:** LangGraph, `langchain-core`, `langchain-groq`
- **HTTP & Tooling:** `httpx`, PyYAML, `pytest`, `pytest-asyncio`
- **Python:** `>=3.12`

## Project Structure

```text
├── alembic/                 # Database migrations
├── app/
│   ├── api/                 # FastAPI routes & schemas (core API + agent runs)
│   ├── auth/                # X-Customer-Subject authentication dependency
│   ├── db/                  # Async SQLAlchemy base & session setup
│   ├── models/              # ORM models (customers, orders, returns, tickets, refunds, policies)
│   ├── policies/            # Policy chunker, embedder, and pgvector retriever
│   ├── schemas/             # Workflow schemas (ResolutionProposal, RunResponse, etc.)
│   ├── services/            # Business logic (tickets, orders, refunds, exceptions)
│   ├── tools/               # Read-only tools bound to the support agent
│   ├── workflows/           # LangGraph state machine & temporary inline policies
│   ├── config.py            # Environment settings
│   └── main.py              # FastAPI app entrypoint & /health route
├── data/policies/           # Versioned Markdown policy documents
├── mock_services/           # Mock shipping & payment gateway FastAPI app
├── scripts/
│   ├── ingest_policies.py   # Idempotent policy ingestion into pgvector
│   └── seed_data.py         # Idempotent seed data for local testing
├── tests/
│   ├── integration/         # Core, agent, RAG, and live Groq smoke tests
│   └── unit/                # Policy RAG unit tests
├── docker-compose.yml       # Local PostgreSQL + pgvector container
└── pyproject.toml           # Project dependencies & pytest config
```

## Getting Started

### 1. Create a virtual environment and install dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your values:

```powershell
Copy-Item .env.example .env
```

Key settings in [app/config.py](app/config.py):

| Variable | Description | Default |
| --- | --- | --- |
| `APP_NAME` | FastAPI app title | `Customer Support Resolution Agent` |
| `DEBUG` | FastAPI debug mode | `false` |
| `DATABASE_URL` | Full async PostgreSQL/Neon URL (optional; overrides `POSTGRES_*`) | `None` |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` / `POSTGRES_HOST` / `POSTGRES_PORT` | Individual PostgreSQL settings | `postgres` / `postgres` / `support_agent` / `localhost` / `5432` |
| `MOCK_SERVICES_URL` | Base URL for mock shipping/payment service | `http://127.0.0.1:8001` |
| `GROQ_API_KEY` | Groq API key (required for live agent runs) | `None` |
| `GROQ_MODEL` | Groq model name | `openai/gpt-oss-120b` |
| `EMBEDDING_PROVIDER` | Embedding provider (`openai` or `fake`) | `openai` |
| `EMBEDDING_MODEL` | Embedding model name | `text-embedding-3-small` |
| `EMBEDDING_DIM` | Vector dimension stored in `pgvector` | `384` |
| `EMBEDDING_API_KEY` | API key for the embedding provider | `None` |
| `EMBEDDING_BASE_URL` | Base URL for OpenAI-compatible embeddings API | `https://api.openai.com/v1` |

### 3. Start PostgreSQL (local option)

If you are not using a hosted database such as Neon:

```powershell
docker compose up -d
```

This starts `pgvector/pgvector:pg16` on port `5432` (configurable via `POSTGRES_PORT`).

### 4. Run migrations, seed data, and ingest policies

```powershell
alembic upgrade head
python scripts/seed_data.py
python scripts/ingest_policies.py --provider fake
```

> Use `--provider openai` (or omit `--provider` when `EMBEDDING_API_KEY` is configured) to generate real embeddings.

### 5. Run the services

Start the mock shipping & payment service (port `8001`):

```powershell
uvicorn mock_services.main:app --reload --port 8001
```

In a second terminal, start the main API (port `8000`):

```powershell
uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

## API Endpoints

All endpoints except `/health` require the `X-Customer-Subject` header set to a valid customer UUID or email.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Check API and database connectivity |
| `POST` | `/tickets` | Create a support ticket for the authenticated customer |
| `GET` | `/orders/{order_id}` | Fetch an order owned by the authenticated customer |
| `GET` | `/orders/{order_id}/refund-eligibility` | Check deterministic refund eligibility for an order |
| `POST` | `/orders/{order_id}/manual-refund` | Execute an idempotent manual refund (temporary Step 1 route) |
| `POST` | `/tickets/{ticket_id}/runs` | Run the LangGraph support resolution workflow on a ticket |

### Seeded Test Data

Running `scripts/seed_data.py` creates:

- **Alice Johnson** — `alice@example.com` (`11111111-1111-1111-1111-111111111111`)
  - `ORD-1001` (`aaaaaaaa-0001-0001-0001-000000000001`) — returned, inspection passed (eligible for refund)
  - `ORD-1002` (`aaaaaaaa-0001-0001-0001-000000000002`) — delivered (not returned)
  - `ORD-1003` (`aaaaaaaa-0001-0001-0001-000000000003`) — already refunded
- **Bob Smith** — `bob@example.com` (`22222222-2222-2222-2222-222222222222`)
  - `ORD-2001` (`bbbbbbbb-0002-0002-0002-000000000001`) — returned, inspection passed

## Testing

Run tests excluding live LLM smoke tests:

```powershell
pytest -m "not live_llm"
```

Run live Groq LLM smoke tests (requires `GROQ_API_KEY`):

```powershell
pytest -m live_llm
```
