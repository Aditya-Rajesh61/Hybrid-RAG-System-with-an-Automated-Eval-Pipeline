"""Structure-aware Markdown chunker preserving header hierarchy in metadata."""

from __future__ import annotations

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


def chunk_markdown(
    markdown_text: str,
    filename: str,
    *,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    headers_to_split_on: list[tuple[str, str]] | None = None,
) -> list[DocumentChunk]:
    """Split Markdown by headers first, then recursively sub-split large sections.

    Args:
        markdown_text: Clean Markdown text produced by the PDF parser.
        filename: Source document filename stored in each chunk's metadata.
        chunk_size: Maximum character length for recursive sub-chunks.
        chunk_overlap: Character overlap between adjacent sub-chunks.
        headers_to_split_on: Markdown header levels mapped to metadata keys.

    Returns:
        Ordered list of ``DocumentChunk`` objects with ``content``,
        ``chunk_index``, and ``metadata`` (filename + header hierarchy).
    """
    if not markdown_text or not markdown_text.strip():
        return []

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on or DEFAULT_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    header_docs = header_splitter.split_text(markdown_text)

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    split_docs = recursive_splitter.split_documents(header_docs)

    chunks: list[DocumentChunk] = []
    for doc in split_docs:
        content = doc.page_content.strip()
        if not content:
            continue
        metadata: dict[str, Any] = {
            "filename": filename,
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
