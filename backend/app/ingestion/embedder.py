"""Dense embedding module backed by the Google Gemini Embedding API."""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable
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
DEFAULT_BATCH_SIZE = 32
HTTP_TIMEOUT_MS = 45_000
INTER_BATCH_SLEEP_SECONDS = 0.35
TRANSIENT_RETRY_DELAYS = (2.0, 5.0, 12.0)
RATE_LIMIT_RETRY_DELAYS = (12.0, 25.0, 45.0, 65.0)

ProgressCallback = Callable[[str, str, int | None], None]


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


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError) or _is_rate_limit_error(exc):
        return True
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (
        503,
        504,
    ):
        return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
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


def _extract_retry_seconds(exc: Exception) -> float | None:
    match = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", str(exc), re.I)
    if match:
        return min(float(match.group(1)) + 1.5, 70.0)
    return None


def _l2_normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return [float(v) for v in values]
    return [float(v) / norm for v in values]


def _embed_batch(
    contents: list[str],
    *,
    task_type: str,
    on_wait: Callable[[float], None] | None = None,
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
    rate_limit_attempts = 0
    transient_attempts = 0

    while True:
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

            if _is_rate_limit_error(exc):
                if rate_limit_attempts >= len(RATE_LIMIT_RETRY_DELAYS):
                    raise
                wait_s = (
                    _extract_retry_seconds(exc)
                    or RATE_LIMIT_RETRY_DELAYS[rate_limit_attempts]
                )
                rate_limit_attempts += 1
            else:
                if transient_attempts >= len(TRANSIENT_RETRY_DELAYS):
                    raise
                wait_s = TRANSIENT_RETRY_DELAYS[transient_attempts]
                transient_attempts += 1

            if on_wait:
                on_wait(wait_s)
            time.sleep(wait_s)

    if response is None and last_exc is not None:
        raise last_exc

    embeddings = response.embeddings or []
    return [_l2_normalize(list(item.values)) for item in embeddings]


def embed_texts(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    *,
    on_progress: ProgressCallback | None = None,
) -> list[list[float]]:
    """Generate L2-normalized dense embeddings for a batch of document chunks.

    Includes inter-batch pacing and automatic rate-limit backoff so large PDFs
    (100+ pages / 1,000+ chunks) complete reliably on Gemini free-tier quotas.

    Args:
        texts: List of text strings to encode.
        batch_size: Number of texts per Gemini API batch request.
        on_progress: Optional callback ``(stage, detail, pct)`` for live status.

    Returns:
        List of float embedding vectors aligned with ``texts``.
    """
    if not texts:
        return []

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

        def _notify_wait(wait_s: float, idx: int = batch_idx, p: int = pct) -> None:
            if on_progress:
                on_progress(
                    "embedding",
                    f"API rate limit — waiting {int(round(wait_s))}s before batch {idx}/{total_batches}…",
                    p,
                )

        results.extend(
            _embed_batch(
                batch,
                task_type="RETRIEVAL_DOCUMENT",
                on_wait=_notify_wait,
            )
        )

        if batch_idx < total_batches:
            time.sleep(INTER_BATCH_SLEEP_SECONDS)

    return results


def embed_query(query: str) -> list[float]:
    """Generate an L2-normalized dense embedding for a single search query."""
    vectors = _embed_batch([query], task_type="RETRIEVAL_QUERY")
    if not vectors:
        raise RuntimeError("Gemini embedding API returned no vector for query.")
    return vectors[0]
