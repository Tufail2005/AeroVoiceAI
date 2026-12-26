"""Isolated Supabase Storage REST adapter for private agent knowledge documents.

Uses server-generated storage keys strictly scoped by organization, agent, and
document UUIDs. Never uses raw user filenames as object keys and never exposes
permanent public URLs or privileged credentials.
"""

import logging
import uuid
from urllib.parse import quote

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

_ALLOWED_EXTENSIONS = {
    "application/pdf": "source.pdf",
    "text/plain": "source.txt",
}


class StorageError(RuntimeError):
    """Sanitized storage error safe to surface without leaking secrets."""

    def __init__(self, code: str, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def build_storage_path(
    *,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    document_id: uuid.UUID,
    content_type: str,
) -> str:
    """Generate a deterministic, traversal-proof private object key."""
    filename = _ALLOWED_EXTENSIONS.get(content_type)
    if filename is None:
        raise ValueError(f"Unsupported content type for storage path: {content_type}")
    return (
        f"organizations/{organization_id}/agents/{agent_id}/"
        f"documents/{document_id}/{filename}"
    )


def validate_storage_path(storage_path: str, *, organization_id: uuid.UUID, agent_id: uuid.UUID) -> None:
    """Verify a storage key belongs strictly to the expected organization and agent."""
    if not storage_path or ".." in storage_path or storage_path.startswith("/"):
        raise StorageError("invalid_storage_path", "Invalid document storage path.")
    expected_prefix = f"organizations/{organization_id}/agents/{agent_id}/documents/"
    if not storage_path.startswith(expected_prefix):
        raise StorageError("invalid_storage_path", "Document storage path scope mismatch.")


class SupabaseStorageClient:
    """Minimal async HTTP client for Supabase Storage REST API."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = (settings.supabase_url or "").rstrip("/")
        self._secret_key = (
            settings.supabase_secret_key.get_secret_value()
            if settings.supabase_secret_key is not None
            else ""
        )
        self._bucket = settings.supabase_storage_bucket
        self._timeout = httpx.Timeout(20.0, connect=5.0)
        self._external_client = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self._base_url and self._secret_key and self._bucket)

    def _headers(self, *, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._secret_key}",
            "apikey": self._secret_key,
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise StorageError(
                "storage_unavailable",
                "Document storage is not configured.",
                status_code=503,
            )

    def _object_url(self, storage_path: str) -> str:
        safe_path = quote(storage_path.lstrip("/"), safe="/")
        safe_bucket = quote(self._bucket, safe="")
        return f"{self._base_url}/storage/v1/object/{safe_bucket}/{safe_path}"

    async def _request(self, method: str, url: str, **kwargs: object) -> httpx.Response:
        if self._external_client is not None:
            return await self._external_client.request(method, url, **kwargs)  # type: ignore[arg-type]
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            return await client.request(method, url, **kwargs)  # type: ignore[arg-type]

    async def upload_bytes(
        self,
        storage_path: str,
        data: bytes,
        *,
        content_type: str,
    ) -> None:
        """Upload raw document bytes to the private bucket."""
        self._require_configured()
        if ".." in storage_path or storage_path.startswith("/"):
            raise StorageError("invalid_storage_path", "Invalid storage path.")
        headers = self._headers(content_type=content_type)
        headers["x-upsert"] = "true"
        try:
            resp = await self._request(
                "POST",
                self._object_url(storage_path),
                headers=headers,
                content=data,
            )
        except httpx.HTTPError as exc:
            logger.warning("storage_upload_error", extra={"exception_type": type(exc).__name__})
            raise StorageError("storage_upload_failed", "Failed to store document.") from exc
        if resp.status_code not in (200, 201):
            logger.warning("storage_upload_rejected", extra={"status_code": resp.status_code})
            raise StorageError(
                "storage_upload_failed",
                "Failed to store document.",
                status_code=resp.status_code,
            )

    async def download_bytes(self, storage_path: str) -> bytes:
        """Download raw document bytes from the private bucket."""
        self._require_configured()
        if ".." in storage_path or storage_path.startswith("/"):
            raise StorageError("invalid_storage_path", "Invalid storage path.")
        try:
            resp = await self._request(
                "GET",
                self._object_url(storage_path),
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            logger.warning("storage_download_error", extra={"exception_type": type(exc).__name__})
            raise StorageError("storage_download_failed", "Failed to read stored document.") from exc
        if resp.status_code == 404:
            raise StorageError(
                "storage_object_not_found",
                "Stored document object not found.",
                status_code=404,
            )
        if resp.status_code != 200:
            raise StorageError(
                "storage_download_failed",
                "Failed to read stored document.",
                status_code=resp.status_code,
            )
        return resp.content

    async def delete_object(self, storage_path: str) -> bool:
        """Delete a single object from the private bucket. Missing objects are treated as clean."""
        self._require_configured()
        if ".." in storage_path or storage_path.startswith("/"):
            raise StorageError("invalid_storage_path", "Invalid storage path.")
        try:
            resp = await self._request(
                "DELETE",
                self._object_url(storage_path),
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            logger.warning("storage_delete_error", extra={"exception_type": type(exc).__name__})
            raise StorageError("storage_delete_failed", "Failed to remove stored document.") from exc
        if resp.status_code in (200, 204, 404):
            return True
        if resp.status_code == 400 and "not found" in resp.text.lower():
            return True
        logger.warning("storage_delete_rejected", extra={"status_code": resp.status_code})
        raise StorageError(
            "storage_delete_failed",
            "Failed to remove stored document.",
            status_code=resp.status_code,
        )

    async def delete_objects(self, storage_paths: list[str]) -> tuple[list[str], list[str]]:
        """Best-effort delete of multiple objects, returning ``(deleted, failed)``."""
        deleted: list[str] = []
        failed: list[str] = []
        for path in storage_paths:
            try:
                await self.delete_object(path)
                deleted.append(path)
            except StorageError:
                failed.append(path)
        return deleted, failed
