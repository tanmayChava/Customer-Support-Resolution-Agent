from collections.abc import AsyncGenerator
from datetime import UTC, datetime

import pytest_asyncio
from sqlalchemy import func, select

from app.config import get_settings
from app.db.session import async_session_maker, engine
from app.models.policy import PolicyChunk, PolicyDocument
from app.policies.embedder import DeterministicFakeEmbedder
from app.policies.retriever import PolicyRetriever
from scripts.ingest_policies import ingest_policies


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_policy_rag_db() -> AsyncGenerator[None, None]:
    """Ingest policies with fake embedder and dispose engine after session."""
    embedder = DeterministicFakeEmbedder(dim=get_settings().EMBEDDING_DIM)
    await ingest_policies(embedder=embedder)
    yield
    await engine.dispose()


async def test_ingest_policies_is_idempotent() -> None:
    """Re-running ingest_policies keeps exactly 6 documents and 12 chunks."""
    embedder = DeterministicFakeEmbedder(dim=get_settings().EMBEDDING_DIM)
    docs_count, chunks_count = await ingest_policies(embedder=embedder)
    assert docs_count == 6
    assert chunks_count == 12

    async with async_session_maker() as session:
        total_docs = (
            await session.execute(select(func.count()).select_from(PolicyDocument))
        ).scalar_one()
        total_chunks = (
            await session.execute(select(func.count()).select_from(PolicyChunk))
        ).scalar_one()

    assert total_docs == 6
    assert total_chunks == 12


async def test_retriever_excludes_expired_refund_v1_and_returns_active_v2() -> None:
    """Active query in 2026 returns refund_policy_v2 and never returns expired refund_policy_v1."""
    embedder = DeterministicFakeEmbedder(dim=get_settings().EMBEDDING_DIM)
    retriever = PolicyRetriever(embedder, default_top_k=5, default_min_similarity=0.15)

    async with async_session_maker() as session:
        results = await retriever.retrieve(
            session,
            "refund eligibility received return passed inspection human reviewer approval",
            as_of=datetime(2026, 6, 1, tzinfo=UTC),
        )

    assert len(results) >= 1
    citation_ids = [item.citation_id for item in results]
    assert any(cid.startswith("refund_policy_v2:") for cid in citation_ids)
    assert not any(cid.startswith("refund_policy_v1:") for cid in citation_ids)
    for item in results:
        assert item.citation_id == f"{item.doc_key}_{item.version}:{item.section_id}"
        assert item.similarity >= 0.15


async def test_retriever_as_of_2025_returns_v1_and_excludes_v2() -> None:
    """Historical as_of in 2025 selects refund_policy_v1 and excludes 2026 policies."""
    embedder = DeterministicFakeEmbedder(dim=get_settings().EMBEDDING_DIM)
    retriever = PolicyRetriever(embedder, default_top_k=5, default_min_similarity=0.1)

    async with async_session_maker() as session:
        results = await retriever.retrieve(
            session,
            "immediate refund without inspection automated approval",
            as_of=datetime(2025, 6, 1, tzinfo=UTC),
        )

    assert len(results) >= 1
    assert all(item.doc_key == "refund_policy" and item.version == "v1" for item in results)
    assert all(item.citation_id.startswith("refund_policy_v1:") for item in results)


async def test_retriever_enforces_minimum_similarity_cutoff() -> None:
    """Setting min_similarity=0.99 filters out non-identical chunks."""
    embedder = DeterministicFakeEmbedder(dim=get_settings().EMBEDDING_DIM)
    retriever = PolicyRetriever(embedder)

    async with async_session_maker() as session:
        results = await retriever.retrieve(
            session,
            "completely unrelated query about refund shipping",
            min_similarity=0.99,
            as_of=datetime(2026, 6, 1, tzinfo=UTC),
        )

    assert results == []
