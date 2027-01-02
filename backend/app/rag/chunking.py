"""Deterministic structure-aware chunker for RAG indexing.

Token estimation note: uses a fast local approximation (~1.3 tokens per word /
~4 chars per token) so ingestion never requires a hosted token-count API call.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from app.rag.extraction import ExtractedBlock, ExtractedDocument

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9₹$€£])")
_QNA_HEADING_RE = re.compile(r"^[A-Z][A-Za-z0-9 '&/\-:,()]{2,88}\?$")
_TITLE_HEADING_RE = re.compile(r"^[A-Z][A-Za-z'&/\-()]+(?: [A-Za-z'&/\-()]+){0,7}:?$")
_CURRENCY_TOKEN_RE = re.compile(r"(?:[₹$€£]|\b(?:INR|USD|EUR|GBP|Rs\.?)\b)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """One self-contained chunk ready for embedding and pgvector persistence."""

    chunk_index: int
    content: str
    page_start: int
    page_end: int
    section_title: str | None
    chunk_type: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token count approximation (~max(words*1.3, chars/4))."""
    stripped = text.strip()
    if not stripped:
        return 0
    words = len(stripped.split())
    by_words = int(round(words * 1.3))
    by_chars = max(1, len(stripped) // 4)
    return max(by_words, by_chars, 1)


def _split_oversized_text(text: str, max_tokens: int) -> list[str]:
    """Split oversized prose by sentence boundary, falling back to word slicing."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    sentences = _SENTENCE_SPLIT_RE.split(text)
    if len(sentences) == 1:
        # Fallback: slice by words.
        words = text.split()
        max_words = max(20, int(max_tokens / 1.3))
        return [
            " ".join(words[i : i + max_words])
            for i in range(0, len(words), max_words)
            if words[i : i + max_words]
        ]

    parts: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sent in sentences:
        sent_tokens = estimate_tokens(sent)
        if sent_tokens > max_tokens:
            if current:
                parts.append(" ".join(current))
                current = []
                current_tokens = 0
            parts.extend(_split_oversized_text(sent, max_tokens))
            continue
        if current and current_tokens + sent_tokens > max_tokens:
            parts.append(" ".join(current))
            current = [sent]
            current_tokens = sent_tokens
        else:
            current.append(sent)
            current_tokens += sent_tokens
    if current:
        parts.append(" ".join(current))
    return parts


def _overlap_tail(text: str, overlap_tokens: int) -> str:
    """Return roughly the last ``overlap_tokens`` words from the same section."""
    if overlap_tokens <= 0:
        return ""
    words = text.split()
    keep = max(1, int(overlap_tokens / 1.3))
    if len(words) <= keep:
        return ""
    return " ".join(words[-keep:])


def _format_table_row_text(
    *,
    doc_title: str,
    section_title: str | None,
    table_title: str | None,
    headers: list[str],
    row: list[str],
    page_number: int,
) -> str:
    """Render a structured table row as self-contained searchable text."""
    lines = [f"Document: {doc_title}"]
    effective_section = section_title or table_title
    if effective_section:
        lines.append(f"Section: {effective_section}")
    for idx, value in enumerate(row):
        header = headers[idx] if idx < len(headers) and headers[idx].strip() else f"Column {idx + 1}"
        cell = value.strip()
        if cell:
            lines.append(f"{header}: {cell}")
    lines.append(f"Source page: {page_number}")
    return "\n".join(lines)


def _is_subheading_line(line: str) -> bool:
    """Return True for standalone Q&A or short title heading lines."""
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return False
    if stripped.startswith("#") and stripped.lstrip("#").strip():
        return True
    if '"' in stripped or _CURRENCY_TOKEN_RE.search(stripped):
        return False
    if stripped.endswith("?"):
        return (
            bool(_QNA_HEADING_RE.match(stripped))
            and len(stripped.split()) <= 14
            and ". " not in stripped
            and "? " not in stripped
        )
    if len(stripped) > 64:
        return False
    return bool(_TITLE_HEADING_RE.match(stripped))


def _split_prose_sections(text: str) -> list[tuple[str | None, str]]:
    """Split a prose block on standalone Q&A/title subheading lines.

    Each returned tuple is ``(subheading, section_text)``. When a subheading is
    present it is kept as the first line of ``section_text`` so both dense and
    full-text retrieval see the heading alongside its answer.
    """
    raw_lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    lines = [line for line in raw_lines if line]
    if not lines:
        return []

    sections: list[tuple[str | None, str]] = []
    current_heading: str | None = None
    body_lines: list[str] = []

    def _emit() -> None:
        nonlocal current_heading, body_lines
        if body_lines:
            body = " ".join(body_lines).strip()
            combined = f"{current_heading}\n{body}" if current_heading else body
            sections.append((current_heading, combined))
        elif current_heading:
            sections.append((current_heading, current_heading))
        current_heading = None
        body_lines = []

    for line in lines:
        if _is_subheading_line(line):
            _emit()
            current_heading = line.lstrip("#").strip().rstrip(":") if line.startswith("#") else line.rstrip(":")
            if line.endswith("?") and not current_heading.endswith("?"):
                current_heading = line
            continue
        body_lines.append(line)

    _emit()
    return sections


def chunk_document(
    doc: ExtractedDocument,
    *,
    target_tokens: int = 140,
    overlap_tokens: int = 20,
    max_tokens: int = 190,
) -> list[ChunkDraft]:
    """Chunk an extracted document deterministically while preserving structure."""
    chunks: list[ChunkDraft] = []
    buffer_texts: list[str] = []
    buffer_section: str | None = None
    buffer_page_start: int | None = None
    buffer_page_end: int | None = None
    buffer_methods: set[str] = set()
    buffer_num_statuses: set[str] = set()
    buffer_warnings: list[str] = []

    def _flush_buffer(*, reset_overlap: bool = True) -> str:
        nonlocal buffer_texts, buffer_page_start, buffer_page_end
        nonlocal buffer_methods, buffer_num_statuses, buffer_warnings
        if not buffer_texts:
            return ""
        combined = "\n\n".join(buffer_texts).strip()
        overlap = "" if reset_overlap else _overlap_tail(combined, overlap_tokens)
        if combined:
            num_status = (
                "unverified"
                if "unverified" in buffer_num_statuses
                else "verified"
                if "verified" in buffer_num_statuses
                else "not_applicable"
            )
            chunks.append(
                ChunkDraft(
                    chunk_index=len(chunks),
                    content=combined,
                    page_start=buffer_page_start or 1,
                    page_end=buffer_page_end or buffer_page_start or 1,
                    section_title=buffer_section,
                    chunk_type="text",
                    token_count=estimate_tokens(combined),
                    metadata={
                        "document_title": doc.title,
                        "extraction_method": sorted(buffer_methods)[0] if buffer_methods else "unknown",
                        "numerical_validation_status": num_status,
                        "warnings": list(dict.fromkeys(buffer_warnings)),
                    },
                )
            )
        buffer_texts = []
        buffer_page_start = None
        buffer_page_end = None
        buffer_methods = set()
        buffer_num_statuses = set()
        buffer_warnings = []
        return overlap

    for block in doc.blocks:
        if block.block_type == "heading":
            _flush_buffer(reset_overlap=True)
            buffer_section = block.section_title or block.text.strip()
            continue

        if block.block_type == "table":
            _flush_buffer(reset_overlap=True)
            _emit_table_chunks(doc, block, chunks, max_tokens=max_tokens)
            continue

        if block.block_type == "faq":
            _flush_buffer(reset_overlap=True)
            _emit_faq_chunks(doc, block, chunks, max_tokens=max_tokens)
            continue

        # Regular paragraph block — split on standalone Q&A/title subheadings first
        # so distinct topics never merge into a single diluted vector.
        sections = _split_prose_sections(block.text.strip())
        if not sections:
            continue

        for subheading, section_text in sections:
            effective_section = subheading or block.section_title
            if subheading is not None:
                if buffer_texts:
                    _flush_buffer(reset_overlap=True)
                buffer_section = effective_section
            elif block.section_title != buffer_section and buffer_texts:
                _flush_buffer(reset_overlap=True)
                buffer_section = effective_section
            elif buffer_section is None:
                buffer_section = effective_section

            for piece in _split_oversized_text(section_text, max_tokens):
                if not piece:
                    continue
                piece_tokens = estimate_tokens(piece)
                current_tokens = estimate_tokens("\n\n".join(buffer_texts)) if buffer_texts else 0
                if buffer_texts and current_tokens + piece_tokens > target_tokens:
                    overlap = _flush_buffer(reset_overlap=False)
                    if overlap:
                        buffer_texts.append(overlap)
                        buffer_page_start = block.page_number
                        buffer_page_end = block.page_number
                if buffer_page_start is None:
                    buffer_page_start = block.page_number
                buffer_page_end = max(buffer_page_end or block.page_number, block.page_number)
                buffer_texts.append(piece)
                buffer_methods.add(block.extraction_method)
                buffer_num_statuses.add(block.numerical_status)
                buffer_warnings.extend(block.warnings)

            if subheading is not None:
                _flush_buffer(reset_overlap=True)
                buffer_section = effective_section

    _flush_buffer(reset_overlap=True)
    return chunks


def _emit_faq_chunks(
    doc: ExtractedDocument,
    block: ExtractedBlock,
    chunks: list[ChunkDraft],
    *,
    max_tokens: int,
) -> None:
    """Keep each FAQ Q&A pair intact as its own chunk whenever possible."""
    for piece in _split_oversized_text(block.text.strip(), max_tokens):
        chunks.append(
            ChunkDraft(
                chunk_index=len(chunks),
                content=piece,
                page_start=block.page_number,
                page_end=block.page_number,
                section_title=block.section_title,
                chunk_type="faq",
                token_count=estimate_tokens(piece),
                metadata={
                    "document_title": doc.title,
                    "extraction_method": block.extraction_method,
                    "numerical_validation_status": block.numerical_status,
                    "warnings": list(block.warnings),
                },
            )
        )


def _emit_table_chunks(
    doc: ExtractedDocument,
    block: ExtractedBlock,
    chunks: list[ChunkDraft],
    *,
    max_tokens: int,
) -> None:
    """Emit each structured table row with headers, title, section, and page number."""
    headers = block.table_headers
    rows = block.table_rows
    if not rows:
        content = block.text.strip()
        if content:
            chunks.append(
                ChunkDraft(
                    chunk_index=len(chunks),
                    content=content,
                    page_start=block.page_number,
                    page_end=block.page_number,
                    section_title=block.section_title or block.table_title,
                    chunk_type="table",
                    token_count=estimate_tokens(content),
                    metadata={
                        "document_title": doc.title,
                        "extraction_method": block.extraction_method,
                        "numerical_validation_status": block.numerical_status,
                        "warnings": list(block.warnings),
                        "table_title": block.table_title,
                        "table_headers": headers,
                    },
                )
            )
        return

    for row in rows:
        formatted = _format_table_row_text(
            doc_title=doc.title,
            section_title=block.section_title,
            table_title=block.table_title,
            headers=headers,
            row=row,
            page_number=block.page_number,
        )
        row_map = {
            (headers[i] if i < len(headers) and headers[i].strip() else f"column_{i+1}"): val.strip()
            for i, val in enumerate(row)
            if val.strip()
        }
        for piece in _split_oversized_text(formatted, max_tokens):
            chunks.append(
                ChunkDraft(
                    chunk_index=len(chunks),
                    content=piece,
                    page_start=block.page_number,
                    page_end=block.page_number,
                    section_title=block.section_title or block.table_title,
                    chunk_type="table_row",
                    token_count=estimate_tokens(piece),
                    metadata={
                        "document_title": doc.title,
                        "extraction_method": block.extraction_method,
                        "numerical_validation_status": block.numerical_status,
                        "warnings": list(block.warnings),
                        "table_title": block.table_title,
                        "table_headers": headers,
                        "row_values": row_map,
                    },
                )
            )
