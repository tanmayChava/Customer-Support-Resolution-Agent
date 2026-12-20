import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from sqlalchemy import delete, func
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

# Ensure project root is importable when invoked as `python scripts/ingest_policies.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.session import async_session_maker, engine
from app.models.policy import PolicyChunk, PolicyDocument
from app.policies.chunker import ParsedPolicyDocument, parse_policy_file
from app.policies.embedder import Embedder, get_embedder

DEFAULT_POLICIES_DIR = PROJECT_ROOT / "data" / "policies"


async def _upsert_document_and_chunks(
    session: AsyncSession,
    parsed_docs: list[ParsedPolicyDocument],
    embeddings_by_doc: list[list[list[float]]],
) -> tuple[int, int]:
    docs_count = 0
    chunks_count = 0

    for doc, chunk_embeddings in zip(parsed_docs, embeddings_by_doc, strict=True):
        doc_stmt = pg_insert(PolicyDocument).values(
            {
                "id": uuid.uuid4(),
                "doc_key": doc.doc_key,
                "version": doc.version,
                "category": doc.category,
                "effective_from": doc.effective_from,
                "effective_to": doc.effective_to,
                "source_uri": doc.source_uri,
            }
        )
        doc_upsert = doc_stmt.on_conflict_do_update(
            index_elements=["doc_key", "version"],
            set_={
                "category": doc_stmt.excluded.category,
                "effective_from": doc_stmt.excluded.effective_from,
                "effective_to": doc_stmt.excluded.effective_to,
                "source_uri": doc_stmt.excluded.source_uri,
                "updated_at": func.now(),
            },
        ).returning(PolicyDocument.id)

        document_id = (await session.execute(doc_upsert)).scalar_one()
        docs_count += 1

        current_section_ids = [chunk.section_id for chunk in doc.chunks]
        await session.execute(
            delete(PolicyChunk).where(
                PolicyChunk.document_id == document_id,
                PolicyChunk.section_id.notin_(current_section_ids),
            )
        )

        chunk_rows = [
            {
                "id": uuid.uuid4(),
                "document_id": document_id,
                "section_id": chunk.section_id,
                "content": chunk.content,
                "embedding": embedding,
                "metadata": chunk.metadata,
            }
            for chunk, embedding in zip(doc.chunks, chunk_embeddings, strict=True)
        ]

        chunk_stmt = pg_insert(PolicyChunk.__table__).values(chunk_rows)
        chunk_upsert = chunk_stmt.on_conflict_do_update(
            index_elements=["document_id", "section_id"],
            set_={
                "content": chunk_stmt.excluded.content,
                "embedding": chunk_stmt.excluded.embedding,
                "metadata": chunk_stmt.excluded.metadata,
            },
        )
        await session.execute(chunk_upsert)
        chunks_count += len(chunk_rows)

    return docs_count, chunks_count


async def ingest_policies(
    policies_dir: Path = DEFAULT_POLICIES_DIR,
    *,
    embedder: Embedder | None = None,
    provider: str | None = None,
    session: AsyncSession | None = None,
) -> tuple[int, int]:
    """Idempotently parse, embed, and upsert all Markdown policy files into pgvector."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory does not exist: {policies_dir}")

    policy_files = sorted(policies_dir.glob("*.md"))
    if not policy_files:
        raise ValueError(f"No Markdown policy files found in {policies_dir}")

    parsed_docs = [
        parse_policy_file(path, base_dir=PROJECT_ROOT) for path in policy_files
    ]
    resolved_embedder = embedder or get_embedder(provider)

    all_contents = [
        chunk.content for doc in parsed_docs for chunk in doc.chunks
    ]
    all_embeddings = await resolved_embedder.embed_texts(all_contents)

    embeddings_by_doc: list[list[list[float]]] = []
    offset = 0
    for doc in parsed_docs:
        count = len(doc.chunks)
        embeddings_by_doc.append(all_embeddings[offset : offset + count])
        offset += count

    if session is not None:
        return await _upsert_document_and_chunks(
            session, parsed_docs, embeddings_by_doc
        )

    async with async_session_maker() as owned_session:
        async with owned_session.begin():
            return await _upsert_document_and_chunks(
                owned_session, parsed_docs, embeddings_by_doc
            )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotently ingest Markdown policy documents into pgvector."
    )
    parser.add_argument(
        "--policies-dir",
        type=Path,
        default=DEFAULT_POLICIES_DIR,
        help="Directory containing policy Markdown files.",
    )
    parser.add_argument(
        "--provider",
        choices=["fake", "openai"],
        default=None,
        help="Embedding provider override (defaults to EMBEDDING_PROVIDER setting).",
    )
    return parser.parse_args(argv)


async def _main() -> None:
    args = _parse_args()
    try:
        docs_count, chunks_count = await ingest_policies(
            policies_dir=args.policies_dir,
            provider=args.provider,
        )
        print(
            f"Ingested {docs_count} policy documents and {chunks_count} policy chunks."
        )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())
