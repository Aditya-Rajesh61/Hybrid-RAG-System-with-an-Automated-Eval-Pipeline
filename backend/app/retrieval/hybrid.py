"""Hybrid retrieval combining dense pgvector and keyword tsvector via RRF."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.retrieval.keyword import keyword_search
from app.retrieval.vector import vector_search


def rrf_fuse(
    vector_results: list[dict[str, Any]],
    keyword_results: list[dict[str, Any]],
    k: int = 60,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """Merge ranked vector and keyword results using Reciprocal Rank Fusion (RRF).

    Each candidate's score is ``sum(1 / (k + rank))`` across the lists in which
    it appears (1-based ranks). Preserves ``vector_rank``, ``keyword_rank``, and
    ``rrf_score`` on every returned chunk for debugging and evaluation.

    Args:
        vector_results: Ranked list from ``vector_search()``.
        keyword_results: Ranked list from ``keyword_search()``.
        k: RRF smoothing constant (standard default: 60).
        top_n: Maximum number of fused chunks to return.

    Returns:
        Fused list of chunk dictionaries ordered by descending ``rrf_score``.
    """
    if top_n <= 0:
        return []

    fused: dict[int, dict[str, Any]] = {}

    for rank, item in enumerate(vector_results, start=1):
        chunk_id = int(item["chunk_id"])
        entry = fused.get(chunk_id)
        if entry is None:
            entry = {
                **item,
                "vector_rank": rank,
                "keyword_rank": None,
                "rrf_score": 0.0,
            }
            fused[chunk_id] = entry
        else:
            entry["vector_rank"] = rank
        entry["rrf_score"] += 1.0 / (k + rank)

    for rank, item in enumerate(keyword_results, start=1):
        chunk_id = int(item["chunk_id"])
        entry = fused.get(chunk_id)
        if entry is None:
            entry = {
                **item,
                "vector_rank": None,
                "keyword_rank": rank,
                "rrf_score": 0.0,
            }
            fused[chunk_id] = entry
        else:
            entry["keyword_rank"] = rank
        entry["rrf_score"] += 1.0 / (k + rank)

    ranked = sorted(
        fused.values(),
        key=lambda c: (
            -float(c["rrf_score"]),
            min(
                c["vector_rank"] if c["vector_rank"] is not None else 10**9,
                c["keyword_rank"] if c["keyword_rank"] is not None else 10**9,
            ),
            int(c["chunk_id"]),
        ),
    )

    results: list[dict[str, Any]] = []
    for entry in ranked[:top_n]:
        rrf_score = round(float(entry["rrf_score"]), 6)
        entry["rrf_score"] = rrf_score
        entry["score"] = rrf_score
        results.append(entry)

    return results


def hybrid_search(
    query: str,
    top_k: int = 20,
    rrf_k: int = 60,
    *,
    document_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Run vector and keyword search in parallel and fuse results with RRF.

    Args:
        query: Natural-language search query.
        top_k: Number of fused candidates to return.
        rrf_k: RRF smoothing constant.
        document_ids: Optional list of document IDs to restrict search to.

    Returns:
        Top ``top_k`` chunks fused via Reciprocal Rank Fusion.
    """
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    candidate_k = max(20, top_k)

    with ThreadPoolExecutor(max_workers=2) as executor:
        vec_future = executor.submit(
            vector_search, cleaned_query, candidate_k, document_ids=document_ids
        )
        kw_future = executor.submit(
            keyword_search, cleaned_query, candidate_k, document_ids=document_ids
        )
        vector_results = vec_future.result()
        keyword_results = kw_future.result()

    return rrf_fuse(vector_results, keyword_results, k=rrf_k, top_n=top_k)
