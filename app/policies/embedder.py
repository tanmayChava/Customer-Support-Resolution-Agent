import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

import httpx

from app.config import get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(ABC):
    """Abstract interface for text embedding providers."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Return the fixed output vector dimensionality."""

    @abstractmethod
    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts into fixed-dimension float vectors."""

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query text into a fixed-dimension float vector."""
        vectors = await self.embed_texts([text])
        return vectors[0]


class OpenAIEmbedder(Embedder):
    """Real OpenAI-compatible HTTP embeddings client using httpx."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        dim: int = 384,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("EMBEDDING_API_KEY is required for OpenAIEmbedder")
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive")
        self._api_key = api_key.strip()
        self._model = model
        self._dim = dim
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._http_client = http_client

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []

        payload = {
            "model": self._model,
            "input": items,
            "dimensions": self._dim,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/embeddings"

        if self._http_client is not None:
            response = await self._http_client.post(url, json=payload, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(url, json=payload, headers=headers)

        response.raise_for_status()
        body = response.json()
        data = sorted(body["data"], key=lambda item: item["index"])
        if len(data) != len(items):
            raise ValueError(
                f"Expected {len(items)} embeddings from provider, got {len(data)}"
            )

        vectors: list[list[float]] = []
        for entry in data:
            vec = [float(x) for x in entry["embedding"]]
            if len(vec) != self._dim:
                raise ValueError(
                    f"Expected embedding dim {self._dim}, got {len(vec)}"
                )
            vectors.append(vec)
        return vectors


class DeterministicFakeEmbedder(Embedder):
    """Deterministic feature-hashed embedder for offline tests and local dev.

    Projects lowercase word unigrams and bigrams into a fixed-dimension vector
    using BLAKE2b hashing and L2-normalizes the result so keyword overlap yields
    meaningful, repeatable cosine similarity scores.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


def get_embedder(provider: str | None = None) -> Embedder:
    """Instantiate the configured Embedder implementation."""
    settings = get_settings()
    selected = (provider or settings.EMBEDDING_PROVIDER).strip().lower()
    if selected == "fake":
        return DeterministicFakeEmbedder(dim=settings.EMBEDDING_DIM)
    if selected == "openai":
        return OpenAIEmbedder(
            api_key=settings.EMBEDDING_API_KEY or "",
            model=settings.EMBEDDING_MODEL,
            dim=settings.EMBEDDING_DIM,
            base_url=settings.EMBEDDING_BASE_URL,
        )
    raise ValueError(f"Unsupported embedding provider: {selected!r}")
