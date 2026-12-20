from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from app.config import get_settings
from app.policies.chunker import parse_policy_file
from app.policies.embedder import DeterministicFakeEmbedder, OpenAIEmbedder
from app.policies.retriever import compile_policy_retrieval_sql

POLICIES_DIR = Path(__file__).resolve().parents[2] / "data" / "policies"


def test_parse_all_six_policy_files() -> None:
    """All 6 synthetic Markdown policies parse cleanly with expected metadata and sections."""
    files = sorted(POLICIES_DIR.glob("*.md"))
    assert len(files) == 6

    parsed = {f.name: parse_policy_file(f, base_dir=POLICIES_DIR.parents[1]) for f in files}
    assert set(parsed.keys()) == {
        "damaged_items_v1.md",
        "escalations_v1.md",
        "refund_policy_v1.md",
        "refund_policy_v2.md",
        "return_processing_v1.md",
        "shipping_delays_v1.md",
    }

    v1 = parsed["refund_policy_v1.md"]
    assert v1.doc_key == "refund_policy"
    assert v1.version == "v1"
    assert v1.effective_to is not None
    assert v1.effective_to < datetime.now(UTC)
    assert [c.section_id for c in v1.chunks] == ["section_1", "section_2"]

    v2 = parsed["refund_policy_v2.md"]
    assert v2.doc_key == "refund_policy"
    assert v2.version == "v2"
    assert v2.effective_to is None
    assert [c.section_id for c in v2.chunks] == ["section_1", "section_2"]
    assert "human reviewer approval" in v2.chunks[1].content.lower()


async def test_deterministic_fake_embedder_is_repeatable_and_normalized() -> None:
    """DeterministicFakeEmbedder outputs fixed-dim unit vectors with lexical similarity."""
    dim = get_settings().EMBEDDING_DIM
    embedder = DeterministicFakeEmbedder(dim=dim)

    vec_a1 = await embedder.embed_query("refund return inspection human reviewer approval")
    vec_a2 = await embedder.embed_query("refund return inspection human reviewer approval")
    vec_related = await embedder.embed_query("refund requires received return and inspection")
    vec_unrelated = await embedder.embed_query("carrier tracking shipping delay package")

    assert len(vec_a1) == dim
    assert vec_a1 == vec_a2

    dot_related = sum(a * b for a, b in zip(vec_a1, vec_related, strict=True))
    dot_unrelated = sum(a * b for a, b in zip(vec_a1, vec_unrelated, strict=True))
    assert dot_related > dot_unrelated


async def test_openai_embedder_calls_embeddings_endpoint() -> None:
    """OpenAIEmbedder sends expected payload and validates output dimensions."""
    captured: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2, 0.3, 0.4, 0.5]},
                    {"index": 0, "embedding": [0.1, 0.2, 0.3, 0.4]},
                ]
            },
        )

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        embedder = OpenAIEmbedder(
            api_key="test-key",
            model="text-embedding-3-small",
            dim=4,
            base_url="https://api.openai.com/v1",
            http_client=client,
        )
        vectors = await embedder.embed_texts(["first", "second"])

    assert captured["url"] == "https://api.openai.com/v1/embeddings"
    assert captured["auth"] == "Bearer test-key"
    assert vectors == [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]]

    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        OpenAIEmbedder(api_key="", dim=4)


def test_compiled_retrieval_sql_includes_effective_date_and_similarity_filters() -> None:
    """Compiled SQL enforces effective_from/effective_to and cosine distance cutoff."""
    dim = get_settings().EMBEDDING_DIM
    sql = compile_policy_retrieval_sql(
        [0.0] * dim,
        top_k=5,
        min_similarity=0.25,
        category="refund",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
    )
    assert "policy_documents.effective_from <=" in sql
    assert "policy_documents.effective_to IS NULL" in sql
    assert "policy_documents.effective_to >" in sql
    assert "policy_chunks.embedding <=>" in sql
    assert "policy_documents.category =" in sql
    assert "LIMIT" in sql
