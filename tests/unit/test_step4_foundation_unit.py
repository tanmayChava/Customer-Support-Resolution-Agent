from app.config import Settings
from app.services.approvals import compute_payload_hash


def test_compute_payload_hash_is_canonical_sha256() -> None:
    """compute_payload_hash produces deterministic 64-char SHA-256 regardless of key order."""
    p1 = {"order_id": "ord-1", "amount_minor": 4999, "nested": {"b": 2, "a": 1}}
    p2 = {"nested": {"a": 1, "b": 2}, "amount_minor": 4999, "order_id": "ord-1"}
    p3 = {"order_id": "ord-1", "amount_minor": 5000, "nested": {"a": 1, "b": 2}}

    h1 = compute_payload_hash(p1)
    h2 = compute_payload_hash(p2)
    h3 = compute_payload_hash(p3)

    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3


def test_checkpoint_database_url_normalizes_asyncpg_and_ssl() -> None:
    """checkpoint_database_url converts asyncpg/ssl query params to psycopg postgresql://."""
    settings = Settings(
        DATABASE_URL="postgresql+asyncpg://user:pass@host.neon.tech/neondb?ssl=require"
    )
    assert (
        settings.checkpoint_database_url
        == "postgresql://user:pass@host.neon.tech/neondb?sslmode=require"
    )

    explicit = Settings(
        DATABASE_URL="postgresql+asyncpg://user:pass@other/db",
        CHECKPOINT_DATABASE_URL="postgresql://ckpt:pw@ckpt-host:5432/ckpt_db",
    )
    assert (
        explicit.checkpoint_database_url
        == "postgresql://ckpt:pw@ckpt-host:5432/ckpt_db"
    )
