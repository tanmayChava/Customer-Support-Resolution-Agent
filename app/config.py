from functools import lru_cache
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_asyncpg_url(raw_url: str) -> str:
    """Normalize a Postgres/Neon URL for SQLAlchemy + asyncpg."""
    parsed = urlparse(raw_url)
    scheme = parsed.scheme
    if scheme in ("postgres", "postgresql"):
        scheme = "postgresql+asyncpg"

    query_params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    sslmode = query_params.pop("sslmode", None)
    query_params.pop("channel_binding", None)
    if sslmode and "ssl" not in query_params:
        query_params["ssl"] = sslmode

    return urlunparse(parsed._replace(scheme=scheme, query=urlencode(query_params)))


def _normalize_psycopg_url(raw_url: str) -> str:
    """Normalize a Postgres/Neon URL for psycopg3 / AsyncPostgresSaver."""
    parsed = urlparse(raw_url)
    scheme = parsed.scheme
    if scheme in ("postgres", "postgresql+asyncpg", "postgresql+psycopg"):
        scheme = "postgresql"

    query_params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    ssl = query_params.pop("ssl", None)
    if ssl and "sslmode" not in query_params:
        query_params["sslmode"] = ssl

    return urlunparse(parsed._replace(scheme=scheme, query=urlencode(query_params)))


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Customer Support Resolution Agent"
    DEBUG: bool = False
    WORKFLOW_MODE: Literal["single", "multi"] = "single"
    MOCK_SERVICES_URL: str = "http://127.0.0.1:8001"
    GROQ_API_KEY: str | None = None
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    EMBEDDING_DIM: int = 384
    EMBEDDING_PROVIDER: str = "openai"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_API_KEY: str | None = None
    EMBEDDING_BASE_URL: str = "https://api.openai.com/v1"

    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_DB: str = "support_agent"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    DATABASE_URL: str | None = None
    CHECKPOINT_DATABASE_URL: str | None = None
    REVIEWER_SUBJECTS: dict[str, str] = {
        "reviewer@support.local": "refund_reviewer",
        "supervisor@support.local": "refund_supervisor",
    }

    @property
    def async_database_url(self) -> str:
        """Return the async SQLAlchemy database URL."""
        if self.DATABASE_URL:
            return _normalize_asyncpg_url(self.DATABASE_URL)
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def checkpoint_database_url(self) -> str:
        """Return the postgresql:// connection URI for LangGraph AsyncPostgresSaver."""
        if self.CHECKPOINT_DATABASE_URL:
            return _normalize_psycopg_url(self.CHECKPOINT_DATABASE_URL)
        if self.DATABASE_URL:
            return _normalize_psycopg_url(self.DATABASE_URL)
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
