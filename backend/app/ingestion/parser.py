"""PDF-to-Markdown parser backed by pymupdf4llm."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import pymupdf4llm


class PageMarkdown(TypedDict):
    """Extracted Markdown content for a single PDF page."""

    page: int
    text: str


def parse_pdf_to_markdown(pdf_path: str | Path) -> list[PageMarkdown]:
    """Convert a PDF file into per-page Markdown with exact 1-based page numbers.

    Args:
        pdf_path: Path to the input PDF file.

    Returns:
        List of ``{"page": int, "text": str}`` dictionaries ordered by page.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        ValueError: If ``pdf_path`` is not a ``.pdf`` file.
    """
    path = Path(pdf_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    raw_pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)

    pages: list[PageMarkdown] = []
    for idx, item in enumerate(raw_pages):
        metadata = item.get("metadata") or {}
        page_num = int(metadata.get("page", idx + 1))
        text = str(item.get("text") or "")
        pages.append({"page": page_num, "text": text})

    return pages
