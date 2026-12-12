"""Local cross-encoder reranker backed by SentenceTransformers (ms-marco-MiniLM-L-6-v2)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

from sentence_transformers import CrossEncoder  # noqa: E402

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker_model_name() -> str:
    """Return the configured cross-encoder model name."""
    return os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)


@lru_cache(maxsize=1)
def _load_cross_encoder(model_name: str) -> CrossEncoder:
    """Load and cache the CrossEncoder model as a process-wide singleton."""
    return CrossEncoder(model_name)


def get_reranker(model_name: str | None = None) -> CrossEncoder:
    """Return the cached CrossEncoder instance."""
    resolved = model_name or get_reranker_model_name()
    return _load_cross_encoder(resolved)


def rerank(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Score (query, chunk) pairs with a cross-encoder and return the top-k chunks.

    Args:
        query: User's search query.
        chunks: Candidate chunk dictionaries (e.g., from ``hybrid_search``).
        top_k: Maximum number of reranked chunks to return.

    Returns:
        Top ``top_k`` chunks sorted by descending ``rerank_score``.
    """
    cleaned_query = query.strip()
    if not cleaned_query or not chunks or top_k <= 0:
        return []

    model = get_reranker()
    pairs = [(cleaned_query, str(chunk.get("content") or "")) for chunk in chunks]
    raw_scores = model.predict(pairs)

    scored: list[dict[str, Any]] = []
    for chunk, raw_score in zip(chunks, raw_scores, strict=True):
        rerank_score = round(float(raw_score), 4)
        enriched = {
            **chunk,
            "rerank_score": rerank_score,
            "score": rerank_score,
        }
        scored.append(enriched)

    scored.sort(key=lambda c: float(c["rerank_score"]), reverse=True)
    return scored[:top_k]
