"""Upload validation for PDF and TXT knowledge base documents."""

import hashlib
import os
import re
from dataclasses import dataclass

ALLOWED_CONTENT_TYPES = frozenset({"application/pdf", "text/plain"})
_EXT_TO_TYPE = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
}
_PDF_MAGIC = b"%PDF-"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class UploadValidationError(ValueError):
    """Sanitized validation error with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    """Validated file bytes and derived metadata."""

    original_filename: str
    display_title: str
    content_type: str
    file_size_bytes: int
    content_sha256: str
    data: bytes


def sanitize_filename(raw_name: str | None) -> str:
    """Strip path segments and control characters to produce a safe filename."""
    if not raw_name:
        raise UploadValidationError("invalid_filename", "A filename is required.")
    base = os.path.basename(raw_name.replace("\\", "/")).strip()
    base = _CONTROL_CHARS_RE.sub("", base)
    if not base or base in (".", ".."):
        raise UploadValidationError("invalid_filename", "Invalid filename.")
    if len(base) > 255:
        root, ext = os.path.splitext(base)
        base = root[: max(1, 255 - len(ext))] + ext
    return base


def derive_display_title(filename: str, override: str | None = None) -> str:
    """Return a clean human-readable document title (1..200 chars)."""
    candidate = (override or "").strip()
    if not candidate:
        stem, _ = os.path.splitext(filename)
        candidate = re.sub(r"[_-]+", " ", stem).strip() or filename
    candidate = _CONTROL_CHARS_RE.sub("", candidate).strip()
    return candidate[:200] if candidate else "Untitled Document"


def validate_upload_bytes(
    *,
    filename: str | None,
    declared_content_type: str | None,
    data: bytes,
    max_bytes: int,
    display_title: str | None = None,
) -> ValidatedUpload:
    """Validate uploaded filename, extension, MIME type, size, signature, and encoding."""
    safe_name = sanitize_filename(filename)
    _, ext = os.path.splitext(safe_name.lower())
    expected_type = _EXT_TO_TYPE.get(ext)
    if expected_type is None:
        raise UploadValidationError(
            "unsupported_file_type",
            "Only PDF (.pdf) and plain text (.txt) files are supported.",
        )

    declared = (declared_content_type or "").split(";", 1)[0].strip().lower()
    if declared and declared not in ("application/octet-stream", expected_type):
        raise UploadValidationError(
            "content_type_mismatch",
            f"File content type '{declared}' does not match extension '{ext}'.",
        )

    size = len(data)
    if size == 0:
        raise UploadValidationError("empty_file", "The uploaded file is empty.")
    if size > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise UploadValidationError(
            "file_too_large",
            f"File exceeds the maximum allowed size of {max_mb} MB.",
        )

    if expected_type == "application/pdf":
        if not data.lstrip().startswith(_PDF_MAGIC):
            raise UploadValidationError(
                "invalid_pdf_signature",
                "The file does not appear to be a valid PDF document.",
            )
    else:
        # Must be valid UTF-8 (with or without BOM) and contain no null bytes.
        if b"\x00" in data:
            raise UploadValidationError(
                "invalid_text_encoding",
                "Plain text files must contain valid UTF-8 text.",
            )
        try:
            decoded = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UploadValidationError(
                "invalid_text_encoding",
                "Plain text files must be UTF-8 encoded.",
            ) from exc
        if not decoded.strip():
            raise UploadValidationError("empty_file", "The uploaded text file contains no readable text.")

    sha256 = hashlib.sha256(data).hexdigest()
    title = derive_display_title(safe_name, display_title)
    return ValidatedUpload(
        original_filename=safe_name,
        display_title=title,
        content_type=expected_type,
        file_size_bytes=size,
        content_sha256=sha256,
        data=data,
    )
