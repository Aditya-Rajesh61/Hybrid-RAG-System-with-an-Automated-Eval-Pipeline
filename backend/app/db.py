"""PostgreSQL connection management and schema initialization."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

DEFAULT_DATABASE_URL = "postgresql://rag_user:rag_password@localhost:5433/rag_db"
DEFAULT_EMBEDDING_DIM = 384


def get_database_url() -> str:
    """Return the configured PostgreSQL connection URL."""
    return os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def get_embedding_dim() -> int:
    """Return the configured embedding vector dimension."""
    raw = os.getenv("EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIM))
    dim = int(raw)
    if dim <= 0:
        raise ValueError(f"EMBEDDING_DIM must be positive, got: {dim}")
    return dim


@contextmanager
def get_connection(*, register_pgvector: bool = True) -> Iterator[psycopg.Connection]:
    """Open a PostgreSQL connection with optional pgvector type registration."""
    conn = psycopg.connect(get_database_url())
    try:
        if register_pgvector:
            register_vector(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Idempotently enable pgvector and create tables and search indexes."""
    embedding_dim = get_embedding_dim()

    with get_connection(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )

            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id SERIAL PRIMARY KEY,
                    document_id INTEGER NOT NULL
                        REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({embedding_dim}) NOT NULL,
                    content_tsv tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', content)
                    ) STORED
                );
                """
            )

            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                    ON chunks (document_id);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                    ON chunks USING hnsw (embedding vector_cosine_ops);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv_gin
                    ON chunks USING gin (content_tsv);
                """
            )
