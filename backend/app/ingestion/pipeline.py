"""End-to-end PDF ingestion pipeline: parse -> chunk -> embed -> store in PostgreSQL."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pgvector import Vector
from psycopg.types.json import Jsonb

from app.db import get_connection
from app.ingestion.chunker import chunk_markdown
from app.ingestion.embedder import embed_texts
from app.ingestion.parser import parse_pdf_to_markdown

ProgressCallback = Callable[[str, str, int | None], None]


def compute_file_sha256(file_path: Path, chunk_bytes: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while block := f.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def ingest_pdf(
    pdf_path: str | Path,
    force: bool = False,
    *,
    enable_ocr: bool = False,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Parse, chunk, embed, and store a PDF document in PostgreSQL.

    Skips files whose SHA-256 hash already exists in ``documents`` unless
    ``force=True`` (which replaces the existing document and its chunks
    atomically within a single database transaction).

    Args:
        pdf_path: Path to the PDF file to ingest.
        force: If True, re-ingest even if the file hash already exists.
        enable_ocr: If True, run selective Gemini Vision OCR on image-only or
            scanned pages.
        on_progress: Optional callback ``(stage, detail, pct)`` for live status.

    Returns:
        Summary dictionary with ``filename``, ``chunks_inserted``, ``ocr_pages``,
        ``skipped``, and ``duration_sec``.
    """
    start = time.perf_counter()
    path = Path(pdf_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    if on_progress:
        on_progress("checking", f"Checking {path.name}…", 2)

    file_hash = compute_file_sha256(path)

    if not force:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM documents WHERE file_hash = %s;",
                    (file_hash,),
                )
                if cur.fetchone() is not None:
                    return {
                        "filename": path.name,
                        "chunks_inserted": 0,
                        "ocr_pages": 0,
                        "skipped": True,
                        "duration_sec": round(time.perf_counter() - start, 2),
                    }

    pages = parse_pdf_to_markdown(
        path,
        enable_ocr=enable_ocr,
        on_progress=on_progress,
    )
    ocr_pages = sum(1 for p in pages if p.get("ocr"))

    if on_progress:
        on_progress("chunking", f"Chunking {len(pages)} pages…", 52)
    chunks = chunk_markdown(pages, filename=path.name)
    del pages

    embeddings = embed_texts(
        [chunk.content for chunk in chunks],
        on_progress=on_progress,
    )

    if len(embeddings) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch: {len(embeddings)} != {len(chunks)}"
        )

    if on_progress:
        on_progress("storing", f"Saving {len(chunks)} chunks to PostgreSQL…", 94)

    with get_connection() as conn:
        with conn.cursor() as cur:
            if force:
                cur.execute(
                    "DELETE FROM documents WHERE file_hash = %s;",
                    (file_hash,),
                )

            cur.execute(
                """
                INSERT INTO documents (filename, file_hash)
                VALUES (%s, %s)
                RETURNING id;
                """,
                (path.name, file_hash),
            )
            row = cur.fetchone()
            if row is None:
                raise RuntimeError("Failed to insert document record.")
            document_id = int(row[0])

            if chunks:
                rows = [
                    (
                        document_id,
                        chunk.chunk_index,
                        chunk.content,
                        Jsonb(chunk.metadata),
                        Vector(embedding),
                    )
                    for chunk, embedding in zip(chunks, embeddings, strict=True)
                ]
                cur.executemany(
                    """
                    INSERT INTO chunks (
                        document_id,
                        chunk_index,
                        content,
                        metadata,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s, %s);
                    """,
                    rows,
                )

    return {
        "filename": path.name,
        "chunks_inserted": len(chunks),
        "ocr_pages": ocr_pages,
        "skipped": False,
        "duration_sec": round(time.perf_counter() - start, 2),
    }
