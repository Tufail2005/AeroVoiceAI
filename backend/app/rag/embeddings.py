"""Gemini Embedding 2 client using the official REST API (no heavy SDK dependency).

Formats documents and queries using task-specific prompts verified against
``gemini-embedding-2`` with ``outputDimensionality=768``. Enforces strict vector
validation: exact dimension count, finite numeric values, and non-zero norm.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from array import array
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_DEFAULT_MAX_RETRIES = 2
_DEFAULT_BASE_BACKOFF_SECONDS = 0.4
_DEFAULT_CONCURRENCY = 2
_DEFAULT_QUERY_CACHE_MAXSIZE = 128
_DEFAULT_QUERY_CACHE_TTL_SECONDS = 1800.0


def normalize_query_for_cache(query: str) -> str:
    """Normalize query text so trivial whitespace/case differences share a cache entry."""
    return " ".join(query.strip().lower().split())


class QueryEmbeddingCache:
    """Bounded, TTL-aware in-memory LRU cache for query embeddings only.

    Stores vectors compactly as ``array('f')`` (4 bytes/float; 128 × 768-d ≈ 384 KiB payload).
    Keys are ``(model, dimensions, normalized_query)``. Tenant isolation is never bypassed
    because RLS is enforced strictly during SQL retrieval.
    """

    def __init__(
        self,
        *,
        maxsize: int = _DEFAULT_QUERY_CACHE_MAXSIZE,
        ttl_seconds: float = _DEFAULT_QUERY_CACHE_TTL_SECONDS,
    ) -> None:
        self._maxsize = max(0, int(maxsize))
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._entries: OrderedDict[tuple[str, int, str], tuple[float, array[float]]] = OrderedDict()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def make_key(model: str, dimensions: int, query: str) -> tuple[str, int, str]:
        return (model, int(dimensions), normalize_query_for_cache(query))

    def get(self, model: str, dimensions: int, query: str) -> list[float] | None:
        if self._maxsize <= 0 or self._ttl_seconds <= 0.0:
            return None
        norm = normalize_query_for_cache(query)
        if not norm:
            return None
        key = (model, int(dimensions), norm)
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, compact = entry
        if time.monotonic() >= expires_at:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return list(compact)

    def set(self, model: str, dimensions: int, query: str, vector: Sequence[float]) -> None:
        if self._maxsize <= 0 or self._ttl_seconds <= 0.0:
            return
        norm = normalize_query_for_cache(query)
        if not norm or not vector:
            return
        key = (model, int(dimensions), norm)
        compact = array("f", vector)
        expires_at = time.monotonic() + self._ttl_seconds
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = (expires_at, compact)
        while len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()


class EmbeddingError(RuntimeError):
    """Sanitized embedding failure safe for API responses and logs."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


def format_document_text(document_title: str, content: str) -> str:
    """Format a document chunk for ``gemini-embedding-2`` asymmetric retrieval."""
    title = (document_title or "Untitled").strip()
    return f"title: {title} | text: {content.strip()}"


def format_query_text(query: str) -> str:
    """Format a search query for ``gemini-embedding-2`` asymmetric retrieval."""
    return f"task: search result | query: {query.strip()}"


def validate_embedding_vector(values: object, *, expected_dimensions: int = 768) -> list[float]:
    """Validate that a returned embedding has exact dimensions, finite floats, and non-zero norm."""
    if not isinstance(values, list) or len(values) != expected_dimensions:
        actual = len(values) if isinstance(values, list) else type(values).__name__
        raise EmbeddingError(
            "invalid_embedding_dimensions",
            f"Expected {expected_dimensions} embedding dimensions, got {actual}.",
        )
    vec: list[float] = []
    sum_sq = 0.0
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise EmbeddingError(
                "invalid_embedding_value",
                "Embedding vector contains a non-numeric value.",
            )
        fval = float(item)
        if not math.isfinite(fval):
            raise EmbeddingError(
                "non_finite_embedding",
                "Embedding vector contains NaN or infinite values.",
            )
        vec.append(fval)
        sum_sq += fval * fval
    if sum_sq <= 0.0 or not math.isfinite(sum_sq):
        raise EmbeddingError("zero_embedding_vector", "Embedding vector has zero norm.")
    return vec


class GeminiEmbeddingClient:
    """Async REST client for ``gemini-embedding-2`` with strict validation & retries."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-2",
        dimensions: int = 768,
        timeout_seconds: float = 10.0,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        http_client: httpx.AsyncClient | None = None,
        cache_maxsize: int = _DEFAULT_QUERY_CACHE_MAXSIZE,
        cache_ttl_seconds: float = _DEFAULT_QUERY_CACHE_TTL_SECONDS,
        query_cache: QueryEmbeddingCache | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._external_client = http_client
        self._query_client: httpx.AsyncClient | None = None
        self._query_cache = (
            query_cache
            if query_cache is not None
            else QueryEmbeddingCache(maxsize=cache_maxsize, ttl_seconds=cache_ttl_seconds)
        )

    @property
    def query_cache(self) -> QueryEmbeddingCache:
        return self._query_cache

    async def aclose(self) -> None:
        """Close the lazily reused query HTTP client if one was created."""
        if self._query_client is not None:
            client = self._query_client
            self._query_client = None
            try:
                await client.aclose()
            except Exception:
                pass

    async def close(self) -> None:
        """Alias for ``aclose()``."""
        await self.aclose()

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _endpoint(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/"
            f"models/{self._model}:embedContent"
        )

    async def _post_once(self, client: httpx.AsyncClient, formatted_text: str) -> httpx.Response:
        return await client.post(
            self._endpoint(),
            headers={
                "x-goog-api-key": self._api_key,
                "Content-Type": "application/json",
            },
            json={
                "model": f"models/{self._model}",
                "content": {"parts": [{"text": formatted_text}]},
                "outputDimensionality": self._dimensions,
            },
            timeout=self._timeout_seconds,
        )

    async def _embed_single(
        self,
        formatted_text: str,
        client: httpx.AsyncClient,
        *,
        max_retries: int | None = None,
    ) -> list[float]:
        if not formatted_text.strip():
            raise EmbeddingError("empty_embedding_input", "Cannot embed empty text.")

        retries = self._max_retries if max_retries is None else max(0, max_retries)
        last_error: EmbeddingError | None = None
        for attempt in range(retries + 1):
            try:
                resp = await self._post_once(client, formatted_text)
            except (httpx.TimeoutException, TimeoutError):
                last_error = EmbeddingError(
                    "embedding_timeout",
                    "Embedding provider timed out.",
                    retryable=True,
                )
            except httpx.HTTPError as exc:
                logger.warning("embedding_http_error", extra={"exception_type": type(exc).__name__})
                last_error = EmbeddingError(
                    "embedding_unavailable",
                    "Embedding provider is temporarily unavailable.",
                    retryable=True,
                )
            else:
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                        raw_values = data["embedding"]["values"]
                    except Exception as exc:
                        raise EmbeddingError(
                            "malformed_embedding_response",
                            "Embedding provider returned an invalid payload.",
                        ) from exc
                    return validate_embedding_vector(
                        raw_values, expected_dimensions=self._dimensions
                    )

                if resp.status_code in (401, 403):
                    raise EmbeddingError(
                        "embedding_auth_failed",
                        "Embedding provider authentication failed.",
                        retryable=False,
                    )
                if resp.status_code in (400, 404):
                    raise EmbeddingError(
                        "embedding_bad_request",
                        "Embedding request was rejected by provider.",
                        retryable=False,
                    )
                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    retry_after_raw = resp.headers.get("Retry-After")
                    delay = _DEFAULT_BASE_BACKOFF_SECONDS * (2**attempt) + random.uniform(0.0, 0.2)
                    if retry_after_raw:
                        try:
                            delay = min(max(float(retry_after_raw), 0.1), 5.0)
                        except ValueError:
                            pass
                    last_error = EmbeddingError(
                        "embedding_rate_limited" if resp.status_code == 429 else "embedding_unavailable",
                        "Embedding provider is temporarily rate limited or unavailable.",
                        retryable=True,
                    )
                    if attempt < retries:
                        await asyncio.sleep(delay)
                        continue
                else:
                    raise EmbeddingError(
                        "embedding_provider_error",
                        f"Embedding provider returned status {resp.status_code}.",
                        retryable=False,
                    )

            if attempt < retries and last_error is not None and last_error.retryable:
                delay = _DEFAULT_BASE_BACKOFF_SECONDS * (2**attempt) + random.uniform(0.0, 0.2)
                await asyncio.sleep(delay)

        assert last_error is not None
        raise last_error

    async def embed_query_with_cache_info(self, query: str) -> tuple[list[float], bool]:
        """Generate or retrieve a cached query embedding, returning ``(vector, cache_hit)``.

        Failed or empty embedding calls are never cached.
        """
        cached = self._query_cache.get(self._model, self._dimensions, query)
        if cached is not None:
            return cached, True

        formatted = format_query_text(query)
        if self._external_client is not None:
            vec = await self._embed_single(formatted, self._external_client, max_retries=0)
        else:
            if self._query_client is None or self._query_client.is_closed:
                self._query_client = httpx.AsyncClient(
                    timeout=self._timeout_seconds,
                    limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
                )
            vec = await self._embed_single(formatted, self._query_client, max_retries=0)
        self._query_cache.set(self._model, self._dimensions, query, vec)
        return vec, False

    async def embed_query(self, query: str) -> list[float]:
        """Generate exactly one validated query embedding (fail-fast, no retries on voice hot path)."""
        vec, _ = await self.embed_query_with_cache_info(query)
        return vec

    async def embed_documents(
        self,
        items: Sequence[tuple[str, str]],
        *,
        concurrency: int = _DEFAULT_CONCURRENCY,
    ) -> list[list[float]]:
        """Generate exactly one validated embedding per ``(title, content)`` pair.

        Preserves input order strictly so chunk-to-vector association is deterministic.
        """
        if not items:
            return []

        sem = asyncio.Semaphore(max(1, concurrency))

        async def _run(client: httpx.AsyncClient, idx: int, title: str, text: str) -> tuple[int, list[float]]:
            async with sem:
                vec = await self._embed_single(format_document_text(title, text), client)
                return idx, vec

        if self._external_client is not None:
            results = await asyncio.gather(
                *[_run(self._external_client, i, t, c) for i, (t, c) in enumerate(items)]
            )
        else:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                results = await asyncio.gather(
                    *[_run(client, i, t, c) for i, (t, c) in enumerate(items)]
                )

        ordered: list[list[float] | None] = [None] * len(items)
        for idx, vec in results:
            ordered[idx] = vec
        assert all(v is not None for v in ordered)
        return [v for v in ordered if v is not None]


class CloudflareEmbeddingClient:
    """Async REST client for Cloudflare Workers AI 768-d embeddings.

    Sends ``{"text": [...], "pooling": self.pooling}`` and shares the bounded
    in-memory ``QueryEmbeddingCache``. Cache keys include ``cloudflare:{model}:{pooling}``
    so vectors never collide across providers or pooling modes.
    """

    def __init__(
        self,
        *,
        account_id: str,
        api_token: str,
        model: str = "@cf/baai/bge-base-en-v1.5",
        pooling: str = "cls",
        dimensions: int = 768,
        timeout_seconds: float = 10.0,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        http_client: httpx.AsyncClient | None = None,
        cache_maxsize: int = _DEFAULT_QUERY_CACHE_MAXSIZE,
        cache_ttl_seconds: float = _DEFAULT_QUERY_CACHE_TTL_SECONDS,
        query_cache: QueryEmbeddingCache | None = None,
    ) -> None:
        self._account_id = account_id.strip()
        self._api_token = api_token.strip()
        self._model = model.strip()
        self._pooling = pooling.strip().lower()
        self._dimensions = int(dimensions)
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._external_client = http_client
        self._query_client: httpx.AsyncClient | None = None
        self._query_cache = (
            query_cache
            if query_cache is not None
            else QueryEmbeddingCache(maxsize=cache_maxsize, ttl_seconds=cache_ttl_seconds)
        )

    @property
    def query_cache(self) -> QueryEmbeddingCache:
        return self._query_cache

    @property
    def model(self) -> str:
        return self._model

    @property
    def pooling(self) -> str:
        return self._pooling

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def _cache_namespace(self) -> str:
        return f"cloudflare:{self._model}:{self._pooling}"

    async def aclose(self) -> None:
        """Close the lazily reused query HTTP client if one was created."""
        if self._query_client is not None:
            client = self._query_client
            self._query_client = None
            try:
                await client.aclose()
            except Exception:
                pass

    async def close(self) -> None:
        """Alias for ``aclose()`` matching ``GeminiEmbeddingClient.close()``."""
        await self.aclose()

    def _endpoint(self) -> str:
        return (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{self._account_id}/ai/run/{self._model}"
        )

    async def _post_batch(
        self,
        client: httpx.AsyncClient,
        texts: list[str],
        *,
        max_retries: int | None = None,
    ) -> list[list[float]]:
        if not texts or any(not t.strip() for t in texts):
            raise EmbeddingError("empty_embedding_input", "Cannot embed empty text.")

        payload: dict[str, Any] = {"text": texts, "pooling": self._pooling}
        retries = self._max_retries if max_retries is None else max(0, max_retries)
        last_error: EmbeddingError | None = None

        for attempt in range(retries + 1):
            try:
                resp = await client.post(
                    self._endpoint(),
                    headers={
                        "Authorization": f"Bearer {self._api_token}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self._timeout_seconds,
                )
            except (httpx.TimeoutException, TimeoutError):
                last_error = EmbeddingError(
                    "embedding_timeout",
                    "Embedding provider timed out.",
                    retryable=True,
                )
            except httpx.HTTPError as exc:
                logger.warning(
                    "cloudflare_embedding_http_error",
                    extra={"exception_type": type(exc).__name__},
                )
                last_error = EmbeddingError(
                    "embedding_unavailable",
                    "Embedding provider is temporarily unavailable.",
                    retryable=True,
                )
            else:
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                        raw_data = body["result"]["data"]
                    except Exception as exc:
                        raise EmbeddingError(
                            "malformed_embedding_response",
                            "Embedding provider returned an invalid payload.",
                        ) from exc
                    if not isinstance(raw_data, list) or len(raw_data) != len(texts):
                        raise EmbeddingError(
                            "malformed_embedding_response",
                            "Embedding provider returned an unexpected batch size.",
                        )
                    return [
                        validate_embedding_vector(v, expected_dimensions=self._dimensions)
                        for v in raw_data
                    ]

                if resp.status_code in (401, 403):
                    raise EmbeddingError(
                        "embedding_auth_failed",
                        "Embedding provider authentication failed.",
                        retryable=False,
                    )
                if resp.status_code in (400, 404):
                    raise EmbeddingError(
                        "embedding_bad_request",
                        "Embedding request was rejected by provider.",
                        retryable=False,
                    )
                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    retry_after_raw = resp.headers.get("Retry-After")
                    delay = _DEFAULT_BASE_BACKOFF_SECONDS * (2**attempt) + random.uniform(0.0, 0.2)
                    if retry_after_raw:
                        try:
                            delay = min(max(float(retry_after_raw), 0.1), 5.0)
                        except ValueError:
                            pass
                    last_error = EmbeddingError(
                        "embedding_rate_limited" if resp.status_code == 429 else "embedding_unavailable",
                        "Embedding provider is temporarily rate limited or unavailable.",
                        retryable=True,
                    )
                    if attempt < retries:
                        await asyncio.sleep(delay)
                        continue
                else:
                    raise EmbeddingError(
                        "embedding_provider_error",
                        f"Embedding provider returned status {resp.status_code}.",
                        retryable=False,
                    )

            if attempt < retries and last_error is not None and last_error.retryable:
                delay = _DEFAULT_BASE_BACKOFF_SECONDS * (2**attempt) + random.uniform(0.0, 0.2)
                await asyncio.sleep(delay)

        assert last_error is not None
        raise last_error

    async def embed_query_with_cache_info(self, query: str) -> tuple[list[float], bool]:
        """Generate or retrieve a cached query embedding, returning ``(vector, cache_hit)``.

        Never falls back to Gemini embeddings and never caches failures/empty inputs.
        """
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingError("empty_embedding_input", "Cannot embed empty text.")

        cached = self._query_cache.get(self._cache_namespace, self._dimensions, cleaned)
        if cached is not None:
            return cached, True

        if self._external_client is not None:
            vecs = await self._post_batch(self._external_client, [cleaned], max_retries=0)
        else:
            if self._query_client is None or self._query_client.is_closed:
                self._query_client = httpx.AsyncClient(
                    timeout=self._timeout_seconds,
                    limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
                )
            vecs = await self._post_batch(self._query_client, [cleaned], max_retries=0)

        vec = vecs[0]
        self._query_cache.set(self._cache_namespace, self._dimensions, cleaned, vec)
        return vec, False

    async def embed_query(self, query: str) -> list[float]:
        """Generate one validated query embedding (fail-fast, no retries on voice hot path)."""
        vec, _ = await self.embed_query_with_cache_info(query)
        return vec

    async def embed_documents(
        self,
        items: Sequence[tuple[str, str]],
        *,
        batch_size: int = 16,
    ) -> list[list[float]]:
        """Generate one validated embedding per ``(title, content)`` pair.

        Preserves input order strictly and never populates the query cache.
        """
        if not items:
            return []

        texts = [
            f"{(title or 'Untitled').strip()}\n\n{content.strip()}"
            if (title or "").strip()
            else content.strip()
            for title, content in items
        ]
        step = max(1, int(batch_size))
        vectors: list[list[float]] = []

        if self._external_client is not None:
            for start in range(0, len(texts), step):
                vectors.extend(await self._post_batch(self._external_client, texts[start : start + step]))
        else:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                for start in range(0, len(texts), step):
                    vectors.extend(await self._post_batch(client, texts[start : start + step]))

        return vectors


EmbeddingClient = GeminiEmbeddingClient | CloudflareEmbeddingClient


def build_embedding_client(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> EmbeddingClient | None:
    """Create the configured embedding client without mixing provider vector spaces."""
    if settings.embedding_provider == "cloudflare" and settings.is_cloudflare_configured:
        return CloudflareEmbeddingClient(
            account_id=settings.cloudflare_account_id.get_secret_value(),  # type: ignore[union-attr]
            api_token=settings.cloudflare_api_token.get_secret_value(),  # type: ignore[union-attr]
            model=settings.cloudflare_embedding_model,
            pooling=settings.cloudflare_embedding_pooling,
            dimensions=settings.embedding_dimensions,
            timeout_seconds=settings.gemini_embedding_timeout_seconds,
            http_client=http_client,
        )
    if settings.is_gemini_configured:
        return GeminiEmbeddingClient(
            api_key=settings.gemini_api_key.get_secret_value(),  # type: ignore[union-attr]
            model=settings.gemini_embedding_model,
            dimensions=settings.gemini_embedding_dimensions,
            timeout_seconds=settings.gemini_embedding_timeout_seconds,
            http_client=http_client,
        )
    return None
