"""Local dense embedding module backed by SentenceTransformers (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

from sentence_transformers import SentenceTransformer  # noqa: E402

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

ProgressCallback = Callable[[str, str, int | None], None]


def get_embedding_model_name() -> str:
    """Return the configured Hugging Face / SentenceTransformer model name."""
    raw = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    # Fall back gracefully if a cloud-only Gemini embedding model name is still in .env
    if not raw or raw.startswith("gemini-embedding"):
        return DEFAULT_EMBEDDING_MODEL
    return raw


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model as a process-wide singleton."""
    return SentenceTransformer(model_name)


def get_embedder(model_name: str | None = None) -> SentenceTransformer:
    """Return the cached SentenceTransformer instance."""
    resolved = model_name or get_embedding_model_name()
    return _load_model(resolved)


def embed_texts(
    texts: list[str],
    batch_size: int = 32,
    *,
    on_progress: ProgressCallback | None = None,
) -> list[list[float]]:
    """Generate L2-normalized dense embeddings for a batch of texts locally.

    Args:
        texts: List of text strings to encode.
        batch_size: Encoding batch size.
        on_progress: Optional callback ``(stage, detail, pct)`` for live status.

    Returns:
        List of float embedding vectors aligned with ``texts``.
    """
    if not texts:
        return []

    model = get_embedder()
    total_batches = math.ceil(len(texts) / batch_size)
    results: list[list[float]] = []

    for batch_idx, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]
        pct = 55 + int(((batch_idx - 1) / total_batches) * 35)
        if on_progress:
            on_progress(
                "embedding",
                f"Embedding batch {batch_idx}/{total_batches} ({len(texts)} chunks)…",
                pct,
            )

        vectors = model.encode(
            batch,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        results.extend(vec.tolist() for vec in vectors)

    return results


def embed_query(query: str) -> list[float]:
    """Generate an L2-normalized dense embedding for a single search query."""
    model_name = get_embedding_model_name()
    model = get_embedder(model_name)
    formatted_query = (
        f"{BGE_QUERY_INSTRUCTION}{query}"
        if "bge" in model_name.lower()
        else query
    )
    vector = model.encode(
        formatted_query,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()
