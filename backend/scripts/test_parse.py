"""CLI sanity-check script for the Day 1 PDF parsing & chunking pipeline."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.chunker import DocumentChunk, chunk_markdown  # noqa: E402
from app.ingestion.parser import parse_pdf_to_markdown  # noqa: E402

TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*\|", re.MULTILINE)


def contains_markdown_table(text: str) -> bool:
    """Return True if ``text`` appears to contain a Markdown table."""
    return bool(TABLE_SEPARATOR_RE.search(text))


def resolve_pdf_path(cli_path: str | None) -> Path:
    """Resolve a user-supplied PDF path or fall back to the first PDF in data/."""
    if cli_path:
        path = Path(cli_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        return path

    data_dir = PROJECT_ROOT / "data"
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in {data_dir}. "
            "Place a PDF in data/ or pass a file path as an argument."
        )
    return pdfs[0]


def select_sample_chunks(chunks: list[DocumentChunk], count: int = 2) -> list[DocumentChunk]:
    """Select up to ``count`` sample chunks, prioritizing one with a Markdown table."""
    if len(chunks) <= count:
        return chunks

    table_chunk = next((c for c in chunks if contains_markdown_table(c.content)), None)
    selected: list[DocumentChunk] = []

    if table_chunk is not None:
        selected.append(table_chunk)

    for chunk in chunks:
        if len(selected) >= count:
            break
        if chunk not in selected:
            selected.append(chunk)

    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse a PDF with pymupdf4llm, chunk the Markdown, and inspect sample chunks."
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=None,
        help="Path to a PDF file (defaults to the first PDF found in data/).",
    )
    args = parser.parse_args()

    try:
        pdf_path = resolve_pdf_path(args.pdf_path)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Parsing PDF: {pdf_path}")
    pages = parse_pdf_to_markdown(pdf_path)
    chunks = chunk_markdown(pages, filename=pdf_path.name)

    total_chunks = len(chunks)
    avg_length = (
        sum(len(c.content) for c in chunks) / total_chunks if total_chunks > 0 else 0.0
    )

    print("\n=== Parse & Chunk Summary ===")
    print(f"Source file:              {pdf_path.name}")
    print(f"Total pages parsed:       {len(pages)}")
    print(f"Total chunks created:     {total_chunks}")
    print(f"Average chunk length:     {avg_length:.1f} chars")

    if not chunks:
        print("\nNo chunks were produced.")
        return 0

    samples = select_sample_chunks(chunks, count=2)
    print(f"\n=== Sample Chunks ({len(samples)}) ===")
    for sample in samples:
        has_table = contains_markdown_table(sample.content)
        preview = sample.content[:500]
        if len(sample.content) > 500:
            preview += "..."

        print("\n" + "-" * 60)
        page_num = sample.metadata.get("page_number", "?")
        print(
            f"Chunk #{sample.chunk_index} "
            f"(page={page_num}, len={len(sample.content)} chars, has_table={has_table})"
        )
        print("Metadata:")
        print(json.dumps(sample.metadata, indent=2, ensure_ascii=False))
        print("\nContent (first 500 chars):")
        print(preview)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
