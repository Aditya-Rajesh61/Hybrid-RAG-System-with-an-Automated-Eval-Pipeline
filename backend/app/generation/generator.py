"""Grounded LLM answer generation with inline citations via Google Gen AI."""

from __future__ import annotations

import os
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

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODEL = "gemini-3.5-flash-lite"
RETRY_DELAYS_SECONDS = (2.0, 5.0)
HTTP_TIMEOUT_MS = 30_000

SYSTEM_INSTRUCTION = (
    "You are a precise document intelligence assistant. "
    "Answer the user's question STRICTLY using the numbered context blocks provided below. "
    "Rules:\n"
    "1. Every factual claim, number, date, or quote MUST include an inline citation "
    "referencing the supporting context block number, e.g. [1] or [2].\n"
    "2. Do NOT use outside knowledge, assumptions, or information not present in the context.\n"
    "3. If the provided context does not contain enough information to answer the question, "
    "explicitly state that the provided documents do not contain enough information to answer "
    "the question — do not guess or fabricate details.\n"
    "4. Keep the answer clear, concise, and faithful to the source text and tables."
)

INSUFFICIENT_CONTEXT_ANSWER = (
    "The provided documents do not contain enough information to answer this question."
)


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


@lru_cache(maxsize=1)
def _build_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=HTTP_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def get_genai_client() -> genai.Client:
    """Return a cached Google Gen AI client configured from GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set a valid key in your .env file."
        )
    return _build_client(api_key)


def format_context_blocks(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks as numbered context blocks with source metadata."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata") or {}
        filename = chunk.get("filename") or metadata.get("filename") or "unknown"
        page_number = metadata.get("page_number")
        page_label = f"Page {page_number}" if page_number is not None else "Page unknown"
        content = str(chunk.get("content") or "").strip()
        blocks.append(f"[{idx}] (Source: {filename}, {page_label})\n{content}")
    return "\n\n---\n\n".join(blocks)


def _is_transient_error(exc: Exception) -> bool:
    """Return True for transient Gemini errors (429/503/504/timeout) that warrant retry/fallback."""
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (429, 503, 504):
        return True
    message = str(exc).upper()
    return any(
        token in message
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "503",
            "UNAVAILABLE",
            "504",
            "DEADLINE_EXCEEDED",
            "TIMED OUT",
            "TIMEOUT",
            "DISCONNECTED",
            "REMOTEPROTOCOL",
            "CONNECTION",
            "RESET",
        )
    )


def _call_gemini(
    client: genai.Client,
    model_name: str,
    user_prompt: str,
) -> Any:
    return client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )


def generate_answer(question: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate a strictly grounded answer with inline citations from retrieved chunks.

    Retries once on 503 UNAVAILABLE from the primary model, then falls back to
    ``FALLBACK_GEMINI_MODEL`` (``gemini-3.5-flash-lite``).

    Args:
        question: User's question.
        chunks: Ordered list of retrieved chunk dictionaries.

    Returns:
        Dictionary containing ``answer``, ``model``, and ``generation_ms``.
    """
    primary_model = get_gemini_model()
    if not chunks:
        return {
            "answer": INSUFFICIENT_CONTEXT_ANSWER,
            "model": primary_model,
            "generation_ms": 0.0,
        }

    client = get_genai_client()
    context_text = format_context_blocks(chunks)
    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer (with inline citations like [1], [2]):"
    )

    fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", FALLBACK_GEMINI_MODEL)
    used_model = primary_model

    start = time.perf_counter()
    response = None
    last_exc: Exception | None = None

    for attempt in range(len(RETRY_DELAYS_SECONDS) + 1):
        try:
            response = _call_gemini(client, primary_model, user_prompt)
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc):
                raise
            if attempt < len(RETRY_DELAYS_SECONDS):
                time.sleep(RETRY_DELAYS_SECONDS[attempt])

    if response is None:
        if fallback_model != primary_model:
            used_model = fallback_model
            response = _call_gemini(client, fallback_model, user_prompt)
        elif last_exc is not None:
            raise last_exc

    generation_ms = round((time.perf_counter() - start) * 1000, 2)
    answer = (response.text or "").strip() or INSUFFICIENT_CONTEXT_ANSWER

    return {
        "answer": answer,
        "model": used_model,
        "generation_ms": generation_ms,
    }
