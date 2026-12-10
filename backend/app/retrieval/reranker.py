"""Lightweight API-based reranker backed by Gemini Flash-Lite JSON scoring."""

from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

DEFAULT_RERANKER_MODEL = "gemini-3.5-flash-lite"
HTTP_TIMEOUT_MS = 30_000
RETRY_DELAYS_SECONDS = (2.0, 5.0)
MAX_SNIPPET_CHARS = 1500

RERANK_SYSTEM_INSTRUCTION = (
    "You are a precise relevance reranker for document retrieval. "
    "Given a user query and a list of numbered document passages, assign each passage "
    "a relevance score from 0.0 to 10.0:\n"
    "- 0.0 to 2.9: irrelevant, off-topic, or does not relate to the query at all.\n"
    "- 3.0 to 6.9: partially related background or mentions related terms.\n"
    "- 7.0 to 10.0: directly answers the query or contains exact supporting facts/numbers.\n"
    "Return ONLY valid JSON of the form: "
    '{"scores": [{"index": 0, "score": 8.5}, ...]} covering every passage index.'
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def get_reranker_model_name() -> str:
    """Return the configured Gemini reranker model name."""
    raw = os.getenv("RERANKER_MODEL", "").strip()
    if raw and "/" not in raw:
        return raw
    return os.getenv("GEMINI_MODEL", DEFAULT_RERANKER_MODEL)


@lru_cache(maxsize=1)
def _build_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=HTTP_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def get_reranker_client() -> genai.Client:
    """Return a cached Google Gen AI client for reranking."""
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


def _parse_scores(raw_text: str, num_chunks: int) -> dict[int, float]:
    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    payload = json.loads(cleaned)
    items = payload.get("scores") if isinstance(payload, dict) else payload
    score_map: dict[int, float] = {}
    if isinstance(items, list):
        for entry in items:
            if not isinstance(entry, dict):
                continue
            try:
                idx = int(entry["index"])
                val = float(entry["score"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= idx < num_chunks:
                score_map[idx] = round(max(0.0, min(10.0, val)), 4)
    return score_map


def rerank(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Score (query, chunk) pairs via Gemini Flash-Lite and return the top-k chunks.

    Args:
        query: User's search query.
        chunks: Candidate chunk dictionaries (e.g., from ``hybrid_search``).
        top_k: Maximum number of reranked chunks to return.

    Returns:
        Top ``top_k`` chunks sorted by descending ``rerank_score`` (0.0 to 10.0).
    """
    cleaned_query = query.strip()
    if not cleaned_query or not chunks or top_k <= 0:
        return []

    passages = []
    for idx, chunk in enumerate(chunks):
        snippet = str(chunk.get("content") or "").strip()[:MAX_SNIPPET_CHARS]
        passages.append(f"[{idx}] {snippet}")

    prompt = (
        f"Query: {cleaned_query}\n\n"
        f"Passages:\n" + "\n\n".join(passages) + "\n\n"
        "Return the JSON scores object."
    )

    client = get_reranker_client()
    model_name = get_reranker_model_name()
    config = types.GenerateContentConfig(
        system_instruction=RERANK_SYSTEM_INSTRUCTION,
        temperature=0.0,
        response_mime_type="application/json",
    )

    response = None
    last_exc: Exception | None = None
    for attempt in range(len(RETRY_DELAYS_SECONDS) + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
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

    raw_text = (response.text or "").strip() if response else ""
    try:
        score_map = _parse_scores(raw_text, len(chunks))
    except (json.JSONDecodeError, ValueError):
        score_map = {}

    scored: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        rerank_score = score_map.get(idx, 0.0)
        enriched = {
            **chunk,
            "rerank_score": rerank_score,
            "score": rerank_score,
        }
        scored.append(enriched)

    scored.sort(key=lambda c: float(c["rerank_score"]), reverse=True)
    return scored[:top_k]
