"""Dense vector retrieval backed by PostgreSQL pgvector cosine similarity."""

from __future__ import annotations

from typing import Any

from pgvector import Vector

from app.db import get_connection
from app.ingestion.embedder import embed_query


def vector_search(
    query: str,
    top_k: int = 5,
    *,
    document_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-k most similar chunks using pgvector cosine similarity.

    Args:
        query: Natural-language search query.
        top_k: Maximum number of chunks to return.
        document_ids: Optional list of document IDs to restrict search to.

    Returns:
        List of chunk dictionaries ordered by descending cosine similarity,
        each containing ``chunk_id``, ``document_id``, ``filename``,
        ``chunk_index``, ``content``, ``metadata``, and ``score``.
    """
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    query_vec = Vector(embed_query(cleaned_query))
    doc_filter = [int(d) for d in document_ids] if document_ids else None

    if doc_filter:
        sql = """
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.filename,
                c.chunk_index,
                c.content,
                c.metadata,
                1 - (c.embedding <=> %s::vector) AS score
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.document_id = ANY(%s::int[])
            ORDER BY c.embedding <=> %s::vector ASC
            LIMIT %s;
        """
        params: tuple[Any, ...] = (query_vec, doc_filter, query_vec, top_k)
    else:
        sql = """
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.filename,
                c.chunk_index,
                c.content,
                c.metadata,
                1 - (c.embedding <=> %s::vector) AS score
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            ORDER BY c.embedding <=> %s::vector ASC
            LIMIT %s;
        """
        params = (query_vec, query_vec, top_k)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        results.append(
            {
                "chunk_id": int(row[0]),
                "document_id": int(row[1]),
                "filename": str(row[2]),
                "chunk_index": int(row[3]),
                "content": str(row[4]),
                "metadata": dict(row[5] or {}),
                "score": round(float(row[6]), 4),
            }
        )

    return results
