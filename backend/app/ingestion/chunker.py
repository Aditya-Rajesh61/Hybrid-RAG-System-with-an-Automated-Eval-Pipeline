"""Structure-aware Markdown chunker preserving page numbers and header hierarchy."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

DEFAULT_HEADERS_TO_SPLIT_ON: list[tuple[str, str]] = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

# Patterns for empty/image placeholder artifacts emitted by PDF-to-Markdown extractors
_IMAGE_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Markdown images: ![alt](path) or ![](...)
    re.compile(r"!\[[^\]]*\]\([^)]*\)"),
    # pymupdf4llm omitted picture markers
    re.compile(
        r"\*\*==> picture \[[^\]]*\] intentionally omitted <==\*\*",
        re.IGNORECASE,
    ),
    re.compile(
        r"----- (?:Start|End) of picture text -----",
        re.IGNORECASE,
    ),
    # HTML image, highlight, underline, or empty placeholder tags
    re.compile(r"<img\b[^>]*>", re.IGNORECASE),
    re.compile(r"</?(?:mark|u|span|sup|sub)\b[^>]*>", re.IGNORECASE),
    re.compile(r"<!--\s*image\s*-->", re.IGNORECASE),
)
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk extracted from a parsed document."""

    content: str
    chunk_index: int
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the chunk into a plain dictionary."""
        return {
            "content": self.content,
            "chunk_index": self.chunk_index,
            "metadata": dict(self.metadata),
        }


def clean_markdown_text(text: str) -> str:
    """Strip image placeholder tags and collapse excessive whitespace."""
    cleaned = text
    for pattern in _IMAGE_PLACEHOLDER_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = _EXCESS_BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _update_header_state(
    active_headers: dict[str, str],
    new_headers: Mapping[str, Any],
    ordered_keys: list[str],
) -> dict[str, str]:
    """Carry active header hierarchy forward across pages, resetting lower levels."""
    if not new_headers:
        return dict(active_headers)

    updated = dict(active_headers)
    for idx, key in enumerate(ordered_keys):
        if key in new_headers:
            updated[key] = str(new_headers[key])
            # Clear deeper header levels unless explicitly set on this same block
            for lower_key in ordered_keys[idx + 1 :]:
                if lower_key not in new_headers:
                    updated.pop(lower_key, None)
    return updated


def chunk_markdown(
    pages: Sequence[Mapping[str, Any]] | str,
    filename: str,
    *,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    min_chunk_length: int = 50,
    headers_to_split_on: list[tuple[str, str]] | None = None,
) -> list[DocumentChunk]:
    """Split per-page Markdown by headers, then recursively sub-split large sections.

    Args:
        pages: Sequence of ``{"page": int, "text": str}`` page dicts (or a raw
            Markdown string, treated as page 1).
        filename: Source document filename stored in each chunk's metadata.
        chunk_size: Maximum character length for recursive sub-chunks.
        chunk_overlap: Character overlap between adjacent sub-chunks.
        min_chunk_length: Minimum character length required to keep a chunk.
        headers_to_split_on: Markdown header levels mapped to metadata keys.

    Returns:
        Ordered list of ``DocumentChunk`` objects with ``content``,
        ``chunk_index``, and ``metadata`` (filename, page_number, and header hierarchy).
    """
    if isinstance(pages, str):
        page_items: list[Mapping[str, Any]] = [{"page": 1, "text": pages}]
    else:
        page_items = list(pages)

    if not page_items:
        return []

    header_spec = headers_to_split_on or DEFAULT_HEADERS_TO_SPLIT_ON
    ordered_header_keys = [key for _, key in header_spec]

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=header_spec,
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[DocumentChunk] = []
    active_headers: dict[str, str] = {}

    for page_item in page_items:
        page_number = int(page_item.get("page", 1))
        cleaned_page = clean_markdown_text(str(page_item.get("text") or ""))
        if not cleaned_page:
            continue

        header_docs = header_splitter.split_text(cleaned_page)
        for doc in header_docs:
            active_headers = _update_header_state(
                active_headers,
                doc.metadata,
                ordered_header_keys,
            )
            doc.metadata = dict(active_headers)

        split_docs = recursive_splitter.split_documents(header_docs)
        for doc in split_docs:
            content = clean_markdown_text(doc.page_content)
            if len(content) < min_chunk_length:
                continue

            metadata: dict[str, Any] = {
                "filename": filename,
                "page_number": page_number,
                **doc.metadata,
            }
            chunks.append(
                DocumentChunk(
                    content=content,
                    chunk_index=len(chunks),
                    metadata=metadata,
                )
            )

    return chunks
