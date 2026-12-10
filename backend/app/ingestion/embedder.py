"""Dense embedding module backed by the Google Gemini Embedding API."""

from __future__ import annotations

import math
import os
import time
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIM = 384
HTTP_TIMEOUT_MS = 30_000
RETRY_DELAYS_SECONDS = (2.0, 5.0)


def get_embedding_model_name() -> str:
    """Return the configured Gemini embedding model name."""
    raw = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    # Gracefully fall back if a local Hugging Face repo id (e.g. BAAI/...) is still in .env
    if not raw or "/" in raw:
        return DEFAULT_EMBEDDING_MODEL
    return raw


def get_embedding_dim() -> int:
    """Return the configured output embedding dimensionality."""
    raw = os.getenv("EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIM))
    dim = int(raw)
    if dim <= 0:
        raise ValueError(f"EMBEDDING_DIM must be positive, got: {dim}")
    return dim


@lru_cache(maxsize=1)
def _build_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=HTTP_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def get_embedder_client() -> genai.Client:
    """Return a cached Google Gen AI client configured from GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set a valid key in your .env file."
        )
    return _build_client(api_key)


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (
        429,
        503,
        504,
    ):
        return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "503",
            "504",
            "UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
            "DISCONNECTED",
            "REMOTEPROTOCOL",
            "CONNECTION",
            "RESET",
        )
    )


def _l2_normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return [float(v) for v in values]
    return [float(v) / norm for v in values]


def _embed_batch(
    contents: list[str],
    *,
    task_type: str,
) -> list[list[float]]:
    client = get_embedder_client()
    model_name = get_embedding_model_name()
    dim = get_embedding_dim()
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=dim,
    )

    response = None
    last_exc: Exception | None = None
    for attempt in range(len(RETRY_DELAYS_SECONDS) + 1):
        try:
            response = client.models.embed_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc):
                raise
            if attempt < len(RETRY_DELAYS_SECONDS):
                time.sleep(RETRY_DELAYS_SECONDS[attempt])

    if response is None and last_exc is not None:
        raise last_exc

    embeddings = response.embeddings or []
    return [_l2_normalize(list(item.values)) for item in embeddings]


def embed_texts(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """Generate L2-normalized dense embeddings for a batch of document chunks.

    Args:
        texts: List of text strings to encode.
        batch_size: Number of texts per Gemini API batch request.

    Returns:
        List of float embedding vectors aligned with ``texts``.
    """
    if not texts:
        return []

    results: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        results.extend(_embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
    return results


def embed_query(query: str) -> list[float]:
    """Generate an L2-normalized dense embedding for a single search query."""
    vectors = _embed_batch([query], task_type="RETRIEVAL_QUERY")
    if not vectors:
        raise RuntimeError("Gemini embedding API returned no vector for query.")
    return vectors[0]
