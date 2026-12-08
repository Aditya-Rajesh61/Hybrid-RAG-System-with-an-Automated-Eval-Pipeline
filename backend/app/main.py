"""FastAPI backend for the Hybrid RAG engine (v1: Baseline Vector RAG)."""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.db import get_connection
from app.generation.generator import generate_answer
from app.retrieval.vector import vector_search

app = FastAPI(
    title="Hybrid RAG API",
    version="0.1.0",
    description="Document Intelligence & Hybrid RAG engine (v1: Vector Search Baseline).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask against indexed documents.")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of chunks to retrieve.")


class SourceItem(BaseModel):
    citation_id: int
    chunk_id: int
    filename: str
    page_number: int | None
    score: float
    content: str


class LatencyMetrics(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    question: str
    mode: str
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


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest) -> QueryResponse:
    """Run baseline vector retrieval (v1) and generate a grounded answer."""
    total_start = time.perf_counter()

    retrieval_start = time.perf_counter()
    try:
        chunks = vector_search(request.question, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Vector retrieval failed: {exc}",
        ) from exc
    retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 2)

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

    sources = [
        SourceItem(
            citation_id=idx,
            chunk_id=int(chunk["chunk_id"]),
            filename=str(chunk["filename"]),
            page_number=_extract_page_number(chunk.get("metadata") or {}),
            score=float(chunk["score"]),
            content=str(chunk["content"]),
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]

    return QueryResponse(
        question=request.question,
        mode="vector",
        answer=str(generation["answer"]),
        sources=sources,
        latency=LatencyMetrics(
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
        ),
    )
