from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import Select, or_, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.policy import PolicyChunk, PolicyDocument
from app.policies.embedder import Embedder


class RetrievedPolicyChunk(BaseModel):
    """Structured policy chunk returned by PolicyRetriever."""

    citation_id: str
    doc_key: str
    version: str
    category: str
    section_id: str
    content: str
    similarity: float
    effective_from: datetime
    effective_to: datetime | None
    source_uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def build_policy_retrieval_query(
    query_embedding: Sequence[float],
    *,
    top_k: int = 5,
    min_similarity: float = 0.2,
    category: str | None = None,
    as_of: datetime | None = None,
) -> Select[Any]:
    """Build the pgvector policy query with mandatory effective-date and similarity filters."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not -1.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be between -1.0 and 1.0")

    expected_dim = get_settings().EMBEDDING_DIM
    vector = [float(v) for v in query_embedding]
    if len(vector) != expected_dim:
        raise ValueError(
            f"Query embedding dim {len(vector)} does not match EMBEDDING_DIM={expected_dim}"
        )

    as_of_utc = _ensure_utc(as_of) if as_of is not None else datetime.now(UTC)
    distance_expr = PolicyChunk.embedding.cosine_distance(vector)
    similarity_expr = (1.0 - distance_expr).label("similarity")
    max_distance = 1.0 - min_similarity

    stmt = (
        select(
            PolicyDocument.doc_key,
            PolicyDocument.version,
            PolicyDocument.category,
            PolicyDocument.effective_from,
            PolicyDocument.effective_to,
            PolicyDocument.source_uri,
            PolicyChunk.section_id,
            PolicyChunk.content,
            PolicyChunk.chunk_metadata,
            similarity_expr,
        )
        .join(PolicyDocument, PolicyChunk.document_id == PolicyDocument.id)
        .where(
            PolicyDocument.effective_from <= as_of_utc,
            or_(
                PolicyDocument.effective_to.is_(None),
                PolicyDocument.effective_to > as_of_utc,
            ),
            distance_expr <= max_distance,
        )
        .order_by(distance_expr.asc())
        .limit(top_k)
    )

    if category is not None:
        stmt = stmt.where(PolicyDocument.category == category)

    return stmt


def compile_policy_retrieval_sql(
    query_embedding: Sequence[float],
    *,
    top_k: int = 5,
    min_similarity: float = 0.2,
    category: str | None = None,
    as_of: datetime | None = None,
) -> str:
    """Compile the pgvector retrieval query to PostgreSQL SQL for inspection/testing."""
    stmt = build_policy_retrieval_query(
        query_embedding,
        top_k=top_k,
        min_similarity=min_similarity,
        category=category,
        as_of=as_of,
    )
    return str(stmt.compile(dialect=postgresql.dialect()))


class PolicyRetriever:
    """Retrieves active, effective-dated policy chunks from pgvector."""

    def __init__(
        self,
        embedder: Embedder,
        *,
        default_top_k: int = 5,
        default_min_similarity: float = 0.2,
    ) -> None:
        self._embedder = embedder
        self._default_top_k = default_top_k
        self._default_min_similarity = default_min_similarity

    async def retrieve(
        self,
        db: AsyncSession,
        query: str,
        *,
        top_k: int | None = None,
        min_similarity: float | None = None,
        category: str | None = None,
        as_of: datetime | None = None,
    ) -> list[RetrievedPolicyChunk]:
        """Embed query and return active policy chunks meeting the similarity cutoff."""
        if not query or not query.strip():
            return []

        resolved_top_k = self._default_top_k if top_k is None else top_k
        resolved_min_sim = (
            self._default_min_similarity if min_similarity is None else min_similarity
        )

        query_embedding = await self._embedder.embed_query(query)
        stmt = build_policy_retrieval_query(
            query_embedding,
            top_k=resolved_top_k,
            min_similarity=resolved_min_sim,
            category=category,
            as_of=as_of,
        )
        rows = (await db.execute(stmt)).all()

        return [
            RetrievedPolicyChunk(
                citation_id=f"{row.doc_key}_{row.version}:{row.section_id}",
                doc_key=row.doc_key,
                version=row.version,
                category=row.category,
                section_id=row.section_id,
                content=row.content,
                similarity=float(row.similarity),
                effective_from=row.effective_from,
                effective_to=row.effective_to,
                source_uri=row.source_uri,
                metadata=dict(row.chunk_metadata or {}),
            )
            for row in rows
        ]


async def retrieve_policies(
    db: AsyncSession,
    *,
    query: str,
    embedder: Embedder,
    top_k: int = 5,
    min_similarity: float = 0.2,
    category: str | None = None,
    as_of: datetime | None = None,
) -> list[RetrievedPolicyChunk]:
    """Convenience wrapper around PolicyRetriever.retrieve."""
    retriever = PolicyRetriever(
        embedder,
        default_top_k=top_k,
        default_min_similarity=min_similarity,
    )
    return await retriever.retrieve(
        db,
        query,
        top_k=top_k,
        min_similarity=min_similarity,
        category=category,
        as_of=as_of,
    )
