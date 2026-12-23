"""FastAPI backend for the Hybrid RAG engine (v1 Vector, v2 Hybrid RRF, v3 Hybrid + Reranker)."""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.db import PROJECT_ROOT, get_connection, init_db
from app.generation.generator import generate_answer
from app.ingestion.pipeline import ingest_pdf
from app.retrieval.hybrid import hybrid_search
from app.retrieval.reranker import rerank
from app.retrieval.vector import vector_search

RetrievalMode = Literal["vector", "hybrid", "hybrid_rerank"]
IngestJobState = Literal["queued", "running", "done", "error"]

DEFAULT_RERANK_SCORE_THRESHOLD = -5.0
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
JOB_TTL_SECONDS = 3600

REFUSAL_MESSAGE = (
    "I could not find enough relevant information in the uploaded documents "
    "to answer this question."
)

logger = logging.getLogger(__name__)

_INGEST_JOBS_LOCK = threading.Lock()
_INGEST_JOBS: dict[str, dict[str, Any]] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Ensure pgvector extension, tables, and indexes exist on startup."""
    try:
        init_db()
    except Exception as exc:
        logger.warning("Startup init_db() failed (will retry on ingest): %s", exc)
    yield


app = FastAPI(
    title="Hybrid RAG API",
    version="0.3.0",
    description=(
        "Document Intelligence & Hybrid RAG engine supporting dense vector search, "
        "hybrid RRF (pgvector + tsvector), cross-encoder reranking, confidence refusal, "
        "async large-PDF ingestion, and optional Gemini Vision OCR."
    ),
    lifespan=lifespan,
)


def get_allowed_origins() -> list[str]:
    """Return allowed CORS origins for local Vite dev and optional cloud deployment."""
    origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    extra = os.getenv("FRONTEND_ORIGIN", "").strip()
    if extra:
        for item in extra.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
    return origins


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_rerank_score_threshold() -> float:
    """Return the minimum cross-encoder score required to answer in hybrid_rerank mode."""
    raw = os.getenv("RERANK_SCORE_THRESHOLD", str(DEFAULT_RERANK_SCORE_THRESHOLD))
    return float(raw)


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int


class DocumentItem(BaseModel):
    id: int
    filename: str
    chunk_count: int
    created_at: str


class IngestResponse(BaseModel):
    filename: str
    chunks_inserted: int
    ocr_pages: int = 0
    skipped: bool
    duration_sec: float


class IngestJobStatus(BaseModel):
    job_id: str
    filename: str
    status: IngestJobState
    stage: str
    detail: str
    progress: int = 0
    result: IngestResponse | None = None
    error: str | None = None


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="Question to ask against indexed documents.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of final chunks passed to generation.",
    )
    mode: RetrievalMode = Field(
        default="hybrid_rerank",
        description="Retrieval pipeline mode: vector, hybrid, or hybrid_rerank.",
    )
    document_ids: list[int] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval to.",
    )


class SourceItem(BaseModel):
    citation_id: int
    chunk_id: int
    filename: str
    page_number: int | None
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    content: str


class LatencyMetrics(BaseModel):
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    question: str
    mode: RetrievalMode
    model: str
    refused: bool
    answer: str
    sources: list[SourceItem]
    latency: LatencyMetrics


def _prune_old_jobs(now: float) -> None:
    expired = [
        jid
        for jid, job in _INGEST_JOBS.items()
        if job["status"] in ("done", "error")
        and (now - job["updated_at"]) > JOB_TTL_SECONDS
    ]
    for jid in expired:
        _INGEST_JOBS.pop(jid, None)


def _update_job(job_id: str, **fields: Any) -> None:
    with _INGEST_JOBS_LOCK:
        job = _INGEST_JOBS.get(job_id)
        if job is not None:
            job.update(fields)
            job["updated_at"] = time.time()


def _serialize_job(job: dict[str, Any]) -> IngestJobStatus:
    return IngestJobStatus(
        job_id=job["job_id"],
        filename=job["filename"],
        status=job["status"],
        stage=job["stage"],
        detail=job["detail"],
        progress=int(job["progress"]),
        result=job["result"],
        error=job["error"],
    )


def _run_ingest_worker(
    job_id: str,
    dest_path: Path,
    job_dir: Path,
    *,
    force: bool,
    enable_ocr: bool,
) -> None:
    """Background worker that ingests a PDF and updates live job progress."""

    def on_progress(stage: str, detail: str, pct: int | None) -> None:
        updates: dict[str, Any] = {
            "status": "running",
            "stage": stage,
            "detail": detail,
        }
        if pct is not None:
            updates["progress"] = max(0, min(99, int(pct)))
        _update_job(job_id, **updates)

    try:
        _update_job(
            job_id,
            status="running",
            stage="starting",
            detail="Initializing database connection…",
            progress=1,
        )
        init_db()
        summary = ingest_pdf(
            dest_path,
            force=force,
            enable_ocr=enable_ocr,
            on_progress=on_progress,
        )
        _update_job(
            job_id,
            status="done",
            stage="done",
            detail="Ingestion complete.",
            progress=100,
            result=IngestResponse(**summary),
            error=None,
        )
    except Exception as exc:
        logger.exception("Background ingestion failed for job %s", job_id)
        _update_job(
            job_id,
            status="error",
            stage="error",
            detail="Ingestion failed.",
            error=str(exc),
        )
    finally:
        # Clean up temporary upload directory so ephemeral cloud disk never fills up
        shutil.rmtree(job_dir, ignore_errors=True)


def _extract_page_number(metadata: dict[str, Any]) -> int | None:
    raw = metadata.get("page_number")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _build_sources(chunks: list[dict[str, Any]]) -> list[SourceItem]:
    return [
        SourceItem(
            citation_id=idx,
            chunk_id=int(chunk["chunk_id"]),
            filename=str(chunk["filename"]),
            page_number=_extract_page_number(chunk.get("metadata") or {}),
            score=float(chunk["score"]),
            vector_rank=(
                int(chunk["vector_rank"])
                if chunk.get("vector_rank") is not None
                else None
            ),
            keyword_rank=(
                int(chunk["keyword_rank"])
                if chunk.get("keyword_rank") is not None
                else None
            ),
            rrf_score=(
                float(chunk["rrf_score"])
                if chunk.get("rrf_score") is not None
                else None
            ),
            rerank_score=(
                float(chunk["rerank_score"])
                if chunk.get("rerank_score") is not None
                else None
            ),
            content=str(chunk["content"]),
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Verify PostgreSQL connectivity and report indexed document/chunk counts."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM documents;")
                doc_count = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM chunks;")
                chunk_count = int(cur.fetchone()[0])
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Database health check failed: {exc}",
        ) from exc

    return HealthResponse(status="ok", documents=doc_count, chunks=chunk_count)


@app.get("/documents", response_model=list[DocumentItem])
def list_documents() -> list[DocumentItem]:
    """List indexed documents and their chunk counts."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        d.id,
                        d.filename,
                        COUNT(c.id) AS chunk_count,
                        d.created_at
                    FROM documents d
                    LEFT JOIN chunks c ON c.document_id = d.id
                    GROUP BY d.id, d.filename, d.created_at
                    ORDER BY d.created_at DESC;
                    """
                )
                rows = cur.fetchall()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to list documents: {exc}",
        ) from exc

    return [
        DocumentItem(
            id=int(row[0]),
            filename=str(row[1]),
            chunk_count=int(row[2]),
            created_at=row[3].isoformat() if hasattr(row[3], "isoformat") else str(row[3]),
        )
        for row in rows
    ]


@app.post(
    "/ingest",
    response_model=IngestJobStatus,
    status_code=status.HTTP_202_ACCEPTED,
)
async def ingest_uploaded_pdf(
    file: UploadFile = File(...),
    force: bool = Form(False),
    enable_ocr: bool = Form(False),
) -> IngestJobStatus:
    """Stream an uploaded PDF to disk and start async ingestion in the background.

    Poll ``GET /ingest/status/{job_id}`` for live progress and final results.
    """
    raw_name = Path(file.filename or "").name
    if not raw_name or not raw_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    job_id = uuid.uuid4().hex
    data_dir = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))
    job_dir = data_dir / f"_job_{job_id}"
    job_dir.mkdir(parents=True, exist_ok=True)
    dest_path = job_dir / raw_name

    total_bytes = 0
    try:
        with dest_path.open("wb") as out_file:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"PDF exceeds the {MAX_UPLOAD_MB} MB upload limit.",
                    )
                out_file.write(chunk)
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to receive uploaded PDF: {exc}",
        ) from exc
    finally:
        await file.close()

    if total_bytes == 0:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    now = time.time()
    job_record: dict[str, Any] = {
        "job_id": job_id,
        "filename": raw_name,
        "status": "queued",
        "stage": "queued",
        "detail": f"Uploaded {raw_name} ({round(total_bytes / (1024 * 1024), 1)} MB). Starting…",
        "progress": 0,
        "result": None,
        "error": None,
        "updated_at": now,
    }
    with _INGEST_JOBS_LOCK:
        _prune_old_jobs(now)
        _INGEST_JOBS[job_id] = job_record

    worker = threading.Thread(
        target=_run_ingest_worker,
        args=(job_id, dest_path, job_dir),
        kwargs={"force": force, "enable_ocr": enable_ocr},
        daemon=True,
    )
    worker.start()

    return _serialize_job(job_record)


@app.get("/ingest/status/{job_id}", response_model=IngestJobStatus)
def get_ingest_status(job_id: str) -> IngestJobStatus:
    """Return live progress and completion status for a background ingestion job."""
    with _INGEST_JOBS_LOCK:
        job = _INGEST_JOBS.get(job_id)
        if job is None:
            raise HTTPException(
                status_code=404,
                detail="Ingestion job not found (it may have expired or the server restarted).",
            )
        return _serialize_job(job)


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest) -> QueryResponse:
    """Run retrieval (vector, hybrid, or hybrid_rerank) and generate a grounded answer."""
    total_start = time.perf_counter()
    rerank_ms = 0.0

    # 1. Retrieval stage
    retrieval_start = time.perf_counter()
    try:
        if request.mode == "vector":
            chunks = vector_search(
                request.question,
                top_k=request.top_k,
                document_ids=request.document_ids,
            )
        elif request.mode == "hybrid":
            chunks = hybrid_search(
                request.question,
                top_k=request.top_k,
                document_ids=request.document_ids,
            )
        else:
            candidates = hybrid_search(
                request.question,
                top_k=max(20, request.top_k),
                document_ids=request.document_ids,
            )
            chunks = candidates
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Retrieval failed ({request.mode}): {exc}",
        ) from exc
    retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 2)

    # 2. Optional Cross-Encoder Reranking stage
    if request.mode == "hybrid_rerank":
        rerank_start = time.perf_counter()
        try:
            chunks = rerank(request.question, chunks, top_k=request.top_k)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Reranking failed: {exc}",
            ) from exc
        rerank_ms = round((time.perf_counter() - rerank_start) * 1000, 2)

        # 3. Confidence-based refusal guardrail (skips LLM call)
        threshold = get_rerank_score_threshold()
        top_rerank_score = (
            float(chunks[0]["rerank_score"]) if chunks else float("-inf")
        )
        if not chunks or top_rerank_score < threshold:
            total_ms = round((time.perf_counter() - total_start) * 1000, 2)
            return QueryResponse(
                question=request.question,
                mode=request.mode,
                model="none",
                refused=True,
                answer=REFUSAL_MESSAGE,
                sources=_build_sources(chunks),
                latency=LatencyMetrics(
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_ms,
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
            )

    # 4. Grounded generation stage
    try:
        generation = generate_answer(request.question, chunks)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Answer generation failed: {exc}",
        ) from exc

    generation_ms = float(generation["generation_ms"])
    total_ms = round((time.perf_counter() - total_start) * 1000, 2)

    return QueryResponse(
        question=request.question,
        mode=request.mode,
        model=str(generation["model"]),
        refused=False,
        answer=str(generation["answer"]),
        sources=_build_sources(chunks),
        latency=LatencyMetrics(
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
        ),
    )
