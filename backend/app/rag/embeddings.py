"""Gemini Embedding 2 client using the official REST API (no heavy SDK dependency).

Formats documents and queries using task-specific prompts verified against
``gemini-embedding-2`` with ``outputDimensionality=768``. Enforces strict vector
validation: exact dimension count, finite numeric values, and non-zero norm.
"""

import asyncio
import logging
import math
import random
from collections.abc import Sequence

import httpx

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_DEFAULT_MAX_RETRIES = 2
_DEFAULT_BASE_BACKOFF_SECONDS = 0.4
_DEFAULT_CONCURRENCY = 2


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
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._external_client = http_client
        self._query_client: httpx.AsyncClient | None = None

    async def close(self) -> None:
        """Close the lazily reused query HTTP client if one was created."""
        if self._query_client is not None:
            client = self._query_client
            self._query_client = None
            try:
                await client.aclose()
            except Exception:
                pass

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

    async def embed_query(self, query: str) -> list[float]:
        """Generate exactly one validated query embedding (fail-fast, no retries on voice hot path)."""
        formatted = format_query_text(query)
        if self._external_client is not None:
            return await self._embed_single(formatted, self._external_client, max_retries=0)
        if self._query_client is None or self._query_client.is_closed:
            self._query_client = httpx.AsyncClient(
                timeout=self._timeout_seconds,
                limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
            )
        return await self._embed_single(formatted, self._query_client, max_retries=0)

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
