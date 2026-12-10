"""FastAPI backend for the Hybrid RAG engine (v1 Vector, v2 Hybrid RRF, v3 Hybrid + Reranker)."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.db import PROJECT_ROOT, get_connection, init_db
from app.generation.generator import generate_answer
from app.ingestion.pipeline import ingest_pdf
from app.retrieval.hybrid import hybrid_search
from app.retrieval.reranker import rerank
from app.retrieval.vector import vector_search

RetrievalMode = Literal["vector", "hybrid", "hybrid_rerank"]

DEFAULT_RERANK_SCORE_THRESHOLD = -5.0
REFUSAL_MESSAGE = (
    "I could not find enough relevant information in the uploaded documents "
    "to answer this question."
)

logger = logging.getLogger(__name__)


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
    version="0.2.0",
    description=(
        "Document Intelligence & Hybrid RAG engine supporting dense vector search, "
        "hybrid RRF (pgvector + tsvector), cross-encoder reranking, and confidence refusal."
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
    skipped: bool
    duration_sec: float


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


@app.post("/ingest", response_model=IngestResponse)
async def ingest_uploaded_pdf(
    file: UploadFile = File(...),
    force: bool = Form(False),
) -> IngestResponse:
    """Upload a PDF file and ingest it into PostgreSQL (parse -> chunk -> embed)."""
    raw_name = Path(file.filename or "").name
    if not raw_name or not raw_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    data_dir = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))
    data_dir.mkdir(parents=True, exist_ok=True)
    dest_path = data_dir / raw_name

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    dest_path.write_bytes(content)

    try:
        init_db()
        summary = ingest_pdf(dest_path, force=force)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"PDF ingestion failed: {exc}",
        ) from exc

    return IngestResponse(**summary)


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest) -> QueryResponse:
    """Run retrieval (vector, hybrid, or hybrid_rerank) and generate a grounded answer."""
    total_start = time.perf_counter()
    rerank_ms = 0.0

    # 1. Retrieval stage
    retrieval_start = time.perf_counter()
    try:
        if request.mode == "vector":
            chunks = vector_search(request.question, top_k=request.top_k)
        elif request.mode == "hybrid":
            chunks = hybrid_search(request.question, top_k=request.top_k)
        else:
            candidates = hybrid_search(
                request.question,
                top_k=max(20, request.top_k),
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
