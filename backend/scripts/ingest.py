"""CLI script to initialize the database and ingest PDF files into PostgreSQL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db import get_connection, init_db  # noqa: E402
from app.ingestion.pipeline import ingest_pdf  # noqa: E402


def resolve_pdf_targets(cli_path: str | None) -> list[Path]:
    """Return a single explicit PDF path or all PDFs found in data/."""
    if cli_path:
        path = Path(cli_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        return [path]

    data_dir = PROJECT_ROOT / "data"
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in {data_dir}. "
            "Place PDFs in data/ or pass an explicit file path."
        )
    return pdfs


def get_db_counts() -> tuple[int, int]:
    """Return (total_documents, total_chunks) currently stored in PostgreSQL."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            doc_count = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM chunks;")
            chunk_count = int(cur.fetchone()[0])
    return doc_count, chunk_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Initialize pgvector schema and ingest PDFs into PostgreSQL."
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=None,
        help="Optional path to a single PDF (defaults to all PDFs in data/).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest files even if their SHA-256 hash already exists in the DB.",
    )
    args = parser.parse_args()

    try:
        pdf_targets = resolve_pdf_targets(args.pdf_path)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Initializing PostgreSQL schema (pgvector + tsvector)...")
    init_db()

    print(f"Ingesting {len(pdf_targets)} PDF file(s)...")
    for pdf in pdf_targets:
        print(f"\n-> Processing: {pdf.name}")
        summary = ingest_pdf(pdf, force=args.force)
        status = "SKIPPED (already ingested)" if summary["skipped"] else "INGESTED"
        print(
            f"   Status: {status} | "
            f"Chunks inserted: {summary['chunks_inserted']} | "
            f"Duration: {summary['duration_sec']:.2f}s"
        )

    total_docs, total_chunks = get_db_counts()
    print("\n=== PostgreSQL Totals ===")
    print(f"Total documents: {total_docs}")
    print(f"Total chunks:    {total_chunks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
