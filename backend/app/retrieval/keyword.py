"""Full-text keyword retrieval backed by PostgreSQL tsvector and GIN index."""

from __future__ import annotations

from typing import Any

from app.db import get_connection


def keyword_search(query: str, top_k: int = 20) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks matching ``query`` via PostgreSQL full-text search.

    Args:
        query: Natural-language search query parsed with ``plainto_tsquery``.
        top_k: Maximum number of matching chunks to return.

    Returns:
        List of chunk dictionaries ordered by descending ``ts_rank_cd`` score,
        matching the schema returned by ``vector_search()``.
    """
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    sql = """
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.filename,
            c.chunk_index,
            c.content,
            c.metadata,
            ts_rank_cd(c.content_tsv, q) AS score
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        CROSS JOIN plainto_tsquery('english', %s) AS q
        WHERE c.content_tsv @@ q
        ORDER BY score DESC
        LIMIT %s;
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (cleaned_query, top_k))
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
