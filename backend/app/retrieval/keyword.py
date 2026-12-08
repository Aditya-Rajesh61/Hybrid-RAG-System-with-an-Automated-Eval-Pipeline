"""Full-text keyword retrieval backed by PostgreSQL tsvector and GIN index."""

from __future__ import annotations

from typing import Any

from app.db import get_connection


def _row_to_chunk(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "chunk_id": int(row[0]),
        "document_id": int(row[1]),
        "filename": str(row[2]),
        "chunk_index": int(row[3]),
        "content": str(row[4]),
        "metadata": dict(row[5] or {}),
        "score": round(float(row[6]), 4),
    }


def keyword_search(query: str, top_k: int = 20) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks matching ``query`` via PostgreSQL full-text search.

    Runs strict AND matching (``plainto_tsquery``) first. If fewer than ``top_k``
    chunks match (common for long natural-language questions or acronyms), falls
    back to an OR-based ``tsquery`` ranked by ``ts_rank_cd`` to fill the
    remaining slots without duplicates.

    Args:
        query: Natural-language search query.
        top_k: Maximum number of matching chunks to return.

    Returns:
        List of chunk dictionaries ordered by relevance, matching the schema
        returned by ``vector_search()``.
    """
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    strict_sql = """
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

    or_fallback_sql = """
        WITH base AS (
            SELECT plainto_tsquery('english', %s)::text AS qtext
        ),
        or_query AS (
            SELECT to_tsquery('english', replace(qtext, ' & ', ' | ')) AS q
            FROM base
            WHERE qtext <> ''
        )
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.filename,
            c.chunk_index,
            c.content,
            c.metadata,
            ts_rank_cd(c.content_tsv, oq.q) AS score
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        CROSS JOIN or_query oq
        WHERE c.content_tsv @@ oq.q
          AND NOT (c.id = ANY(%s::int[]))
        ORDER BY score DESC
        LIMIT %s;
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(strict_sql, (cleaned_query, top_k))
            strict_rows = cur.fetchall()

            results = [_row_to_chunk(row) for row in strict_rows]
            remaining = top_k - len(results)

            if remaining > 0:
                seen_ids = [item["chunk_id"] for item in results]
                cur.execute(or_fallback_sql, (cleaned_query, seen_ids, remaining))
                fallback_rows = cur.fetchall()
                results.extend(_row_to_chunk(row) for row in fallback_rows)

    return results
