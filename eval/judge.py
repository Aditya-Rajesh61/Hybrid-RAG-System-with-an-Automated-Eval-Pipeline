"""Lightweight LLM-as-a-Judge evaluator using google-genai (JSON output)."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

DEFAULT_JUDGE_MODEL = "gemini-3.5-flash-lite"
HTTP_TIMEOUT_MS = 30_000
RETRY_DELAYS_SECONDS = (2.0, 5.0)

JUDGE_SYSTEM_INSTRUCTION = (
    "You are an impartial, strict RAG evaluation judge. "
    "Evaluate the assistant's answer against the user's question and the retrieved context.\n"
    "Return ONLY a valid JSON object with exactly three keys:\n"
    '- "faithfulness": float between 0.0 and 1.0 (1.0 = every factual claim and number is '
    "strictly supported by the retrieved context; 0.0 = fabricated or contradicts context).\n"
    '- "answer_relevance": float between 0.0 and 1.0 (1.0 = directly, accurately, and '
    "completely addresses the user's question; 0.0 = evades or fails to answer).\n"
    '- "reason": a concise 1-sentence justification.'
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def get_judge_model() -> str:
    """Return the configured Gemini judge model name."""
    return os.getenv("GEMINI_JUDGE_MODEL") or os.getenv(
        "GEMINI_MODEL", DEFAULT_JUDGE_MODEL
    )


@lru_cache(maxsize=1)
def _build_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=HTTP_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def get_judge_client() -> genai.Client:
    """Return a cached Google Gen AI client for evaluation judging."""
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


def _clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(max(0.0, min(1.0, score)), 4)


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    data = json.loads(cleaned)
    return {
        "faithfulness": _clamp_score(data.get("faithfulness", 0.0)),
        "answer_relevance": _clamp_score(data.get("answer_relevance", 0.0)),
        "reason": str(data.get("reason") or "").strip(),
    }


def judge_answer(
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score a non-refused RAG answer on faithfulness and answer relevance.

    Args:
        question: Original user question.
        answer: Generated RAG answer.
        sources: List of retrieved source dicts returned by ``POST /query``.

    Returns:
        Dictionary with ``faithfulness`` (0.0-1.0), ``answer_relevance``
        (0.0-1.0), and ``reason`` (1-sentence justification).
    """
    client = get_judge_client()
    model_name = get_judge_model()

    context_blocks = []
    for src in sources:
        cid = src.get("citation_id", "?")
        page = src.get("page_number", "?")
        content = str(src.get("content") or "").strip()
        context_blocks.append(f"[{cid}] (Page {page})\n{content}")
    context_str = "\n\n---\n\n".join(context_blocks) if context_blocks else "(empty)"

    prompt = (
        f"Question:\n{question}\n\n"
        f"Retrieved Context:\n{context_str}\n\n"
        f"Assistant Answer:\n{answer}\n\n"
        "Return the JSON evaluation object."
    )

    config = types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM_INSTRUCTION,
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

    raw_text = (response.text or "").strip()
    try:
        return _parse_judge_json(raw_text)
    except (json.JSONDecodeError, ValueError) as exc:
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "reason": f"Judge returned invalid JSON ({exc}): {raw_text[:120]}",
        }
