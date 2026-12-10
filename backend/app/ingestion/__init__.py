"""Document ingestion package (parsing, chunking, embedding, and DB pipeline)."""

from app.ingestion.chunker import DocumentChunk, chunk_markdown
from app.ingestion.embedder import embed_query, embed_texts, get_embedder_client
from app.ingestion.parser import PageMarkdown, parse_pdf_to_markdown
from app.ingestion.pipeline import ingest_pdf

__all__ = [
    "DocumentChunk",
    "PageMarkdown",
    "chunk_markdown",
    "embed_query",
    "embed_texts",
    "get_embedder_client",
    "ingest_pdf",
    "parse_pdf_to_markdown",
]
