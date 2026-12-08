"""PDF-to-Markdown parser backed by Docling."""

from __future__ import annotations

from pathlib import Path

from docling.document_converter import DocumentConverter


def parse_pdf_to_markdown(
    pdf_path: str | Path,
    converter: DocumentConverter | None = None,
) -> str:
    """Convert a PDF file into clean Markdown preserving tables and headings.

    Args:
        pdf_path: Path to the input PDF file.
        converter: Optional pre-initialized ``DocumentConverter`` instance for
            reusing loaded models across multiple documents.

    Returns:
        Extracted document content formatted as Markdown.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        ValueError: If ``pdf_path`` is not a ``.pdf`` file.
    """
    path = Path(pdf_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    doc_converter = converter or DocumentConverter()
    result = doc_converter.convert(path)
    return result.document.export_to_markdown()
