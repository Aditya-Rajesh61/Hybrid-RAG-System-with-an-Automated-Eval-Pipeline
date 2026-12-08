"""Local dense embedding module backed by SentenceTransformers."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

from sentence_transformers import SentenceTransformer  # noqa: E402

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def get_embedding_model_name() -> str:
    """Return the configured Hugging Face / SentenceTransformer model name."""
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model as a process-wide singleton."""
    return SentenceTransformer(model_name)


def get_embedder(model_name: str | None = None) -> SentenceTransformer:
    """Return the cached SentenceTransformer instance."""
    resolved = model_name or get_embedding_model_name()
    return _load_model(resolved)


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Generate L2-normalized dense embeddings for a batch of texts.

    Args:
        texts: List of text strings to encode.
        batch_size: Encoding batch size.

    Returns:
        List of float embedding vectors aligned with ``texts``.
    """
    if not texts:
        return []

    model = get_embedder()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vec.tolist() for vec in vectors]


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
