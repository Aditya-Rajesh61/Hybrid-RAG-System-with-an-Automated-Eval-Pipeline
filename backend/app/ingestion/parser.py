"""PDF-to-Markdown parser backed by pymupdf4llm, native PyMuPDF fallback, and optional Gemini Vision OCR."""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NotRequired, TypedDict

import pymupdf
import pymupdf4llm
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_OCR_MODEL = "gemini-3.5-flash-lite"
PARSE_BATCH_PAGES = 10
OCR_HTTP_TIMEOUT_MS = 45_000
OCR_DPI = 150
OCR_SPARSE_TEXT_CHARS = 100
OCR_MIN_TEXT_NO_IMAGE_CHARS = 30
OCR_PACING_SECONDS = 0.5
OCR_RETRY_DELAYS = (3.0, 10.0, 25.0)

OCR_PROMPT = (
    "Transcribe all visible text, handwritten notes, headings, bullet points, "
    "formulas, tables, and diagram labels from this document page into clean Markdown. "
    "Preserve structure and exact numbers/symbols. "
    "If the page has no readable text (e.g., a blank page or pure decorative cover), "
    "return an empty string. Output ONLY the transcribed content with no preamble."
)

ProgressCallback = Callable[[str, str, int | None], None]


class PageMarkdown(TypedDict):
    """Extracted Markdown content for a single PDF page."""

    page: int
    text: str
    ocr: NotRequired[bool]


@lru_cache(maxsize=1)
def _build_ocr_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=OCR_HTTP_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _get_ocr_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not configured. OCR requires a valid Gemini API key."
        )
    return _build_ocr_client(api_key)


def _get_ocr_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_OCR_MODEL).strip() or DEFAULT_OCR_MODEL


def _is_transient_ocr_error(exc: Exception) -> bool:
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


def _extract_retry_seconds(exc: Exception) -> float | None:
    match = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", str(exc), re.I)
    if match:
        return min(float(match.group(1)) + 1.0, 65.0)
    return None


def _ocr_page_png(png_bytes: bytes) -> str:
    """Send a rendered PDF page PNG to Gemini Vision for Markdown transcription."""
    client = _get_ocr_client()
    model_name = _get_ocr_model()
    image_part = types.Part.from_bytes(data=png_bytes, mime_type="image/png")
    config = types.GenerateContentConfig(temperature=0.0)

    last_exc: Exception | None = None
    for attempt in range(len(OCR_RETRY_DELAYS) + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[image_part, OCR_PROMPT],
                config=config,
            )
            return (response.text or "").strip()
        except Exception as exc:
            last_exc = exc
            if not _is_transient_ocr_error(exc):
                raise
            if attempt < len(OCR_RETRY_DELAYS):
                wait_s = _extract_retry_seconds(exc) or OCR_RETRY_DELAYS[attempt]
                time.sleep(wait_s)

    if last_exc is not None:
        raise last_exc
    return ""


def _should_ocr_page(extracted_text: str, has_images: bool) -> bool:
    """Return True if a page looks scanned or image-heavy with little selectable text."""
    text_len = len(extracted_text.strip())
    if has_images and text_len < OCR_SPARSE_TEXT_CHARS:
        return True
    if text_len < OCR_MIN_TEXT_NO_IMAGE_CHARS:
        return True
    return False


def parse_pdf_to_markdown(
    pdf_path: str | Path,
    *,
    use_layout: bool = False,
    enable_ocr: bool = False,
    on_progress: ProgressCallback | None = None,
) -> list[PageMarkdown]:
    """Convert a PDF file into per-page Markdown with exact 1-based page numbers.

    Uses ``pymupdf4llm`` in small page batches to preserve Markdown tables and
    headings while emitting smooth progress updates, automatically falls back
    to PyMuPDF's native ``page.get_text("text")`` on any page where
    ``pymupdf4llm`` drops selectable text (common in PowerPoint slides with
    full-page background gradients), and optionally runs selective Gemini
    Vision OCR on image-only / scanned pages when ``enable_ocr=True``.

    Args:
        pdf_path: Path to the input PDF file.
        use_layout: Whether to enable pymupdf_layout's ML layout engine
            (slower on CPU; defaults to False for fast born-digital PDFs).
        enable_ocr: If True, run Gemini Vision OCR on pages with sparse/no
            selectable text (e.g., scanned pages or handwritten slide images).
        on_progress: Optional callback ``(stage, detail, pct)`` for live status.

    Returns:
        List of ``{"page": int, "text": str, "ocr": bool}`` dictionaries.
    """
    path = Path(pdf_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    if hasattr(pymupdf4llm, "use_layout"):
        pymupdf4llm.use_layout(use_layout)

    pages: list[PageMarkdown] = []
    ocr_candidate_indices: list[int] = []

    with pymupdf.open(str(path)) as doc:
        total_pages = len(doc)
        if on_progress:
            on_progress(
                "parsing",
                f"Parsing {total_pages} pages from {path.name}…",
                5,
            )

        parse_pct_span = 15 if enable_ocr else 42

        for batch_start in range(0, total_pages, PARSE_BATCH_PAGES):
            batch_end = min(batch_start + PARSE_BATCH_PAGES, total_pages)
            page_indices = list(range(batch_start, batch_end))

            kwargs: dict[str, object] = {
                "pages": page_indices,
                "page_chunks": True,
            }
            if use_layout:
                kwargs["use_ocr"] = False

            raw_batch = pymupdf4llm.to_markdown(str(path), **kwargs)

            for offset, item in enumerate(raw_batch):
                idx = batch_start + offset
                metadata = item.get("metadata") or {}
                page_num = int(metadata.get("page", idx + 1))
                md_text = str(item.get("text") or "").strip()

                plain_text = ""
                has_images = False
                if idx < total_pages:
                    pdf_page = doc[idx]
                    plain_text = (pdf_page.get_text("text") or "").strip()
                    if enable_ocr:
                        has_images = bool(pdf_page.get_images(full=False))

                if plain_text and len(md_text) < 0.5 * len(plain_text):
                    chosen_text = plain_text
                else:
                    chosen_text = md_text

                pages.append({"page": page_num, "text": chosen_text, "ocr": False})

                if enable_ocr and idx < total_pages and _should_ocr_page(chosen_text, has_images):
                    ocr_candidate_indices.append(idx)

            del raw_batch

            if on_progress:
                pct = 5 + int((batch_end / max(1, total_pages)) * parse_pct_span)
                on_progress(
                    "parsing",
                    f"Parsed pages {batch_end}/{total_pages}…",
                    pct,
                )

        if enable_ocr and ocr_candidate_indices:
            total_ocr = len(ocr_candidate_indices)
            for ocr_pos, idx in enumerate(ocr_candidate_indices, start=1):
                page_num = pages[idx]["page"]
                pct = 20 + int((ocr_pos / total_ocr) * 30)
                if on_progress:
                    on_progress(
                        "ocr",
                        f"Vision OCR on page {page_num}/{total_pages} ({ocr_pos}/{total_ocr} image pages)…",
                        pct,
                    )

                try:
                    pixmap = doc[idx].get_pixmap(dpi=OCR_DPI, alpha=False)
                    png_bytes = pixmap.tobytes("png")
                    del pixmap
                    ocr_text = _ocr_page_png(png_bytes)
                    del png_bytes

                    if ocr_text:
                        existing = pages[idx]["text"].strip()
                        if existing and existing.lower() not in ocr_text.lower():
                            pages[idx]["text"] = f"{existing}\n\n{ocr_text}"
                        else:
                            pages[idx]["text"] = ocr_text
                        pages[idx]["ocr"] = True
                except Exception as exc:
                    logger.warning(
                        "Vision OCR failed on page %s of %s: %s",
                        page_num,
                        path.name,
                        exc,
                    )

                if ocr_pos < total_ocr:
                    time.sleep(OCR_PACING_SECONDS)

    return pages
