"""
Document ingestion pipeline:
  Upload → Extract Text → Clean → Chunk → Embed → Store in FAISS
"""
import uuid
import re
import time
from pathlib import Path
from typing import Optional
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

CHUNK_SIZE = 500      # characters per chunk (not tokens)
CHUNK_OVERLAP = 100   # character overlap between chunks


def extract_text(file_path: Path, file_type: str) -> str:
    """Extract plain text from supported file types."""
    file_type = file_type.lower().strip(".")

    if file_type == "txt":
        return file_path.read_text(encoding="utf-8", errors="replace")

    elif file_type == "md":
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        # Remove markdown formatting
        raw = re.sub(r'#+\s', '', raw)        # headings
        raw = re.sub(r'\*\*|__|\*|_', '', raw)  # bold/italic
        raw = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', raw)  # links
        return raw

    elif file_type == "pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            pages = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n\n".join(pages)
        except Exception as e:
            raise ValueError(f"PDF extraction failed: {e}")

    elif file_type in ("docx", "doc"):
        try:
            from docx import Document
            doc = Document(str(file_path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs)
        except Exception as e:
            raise ValueError(f"DOCX extraction failed: {e}")

    else:
        raise ValueError(f"Unsupported file type: {file_type}")


def clean_text(text: str) -> str:
    """Remove excessive whitespace and non-printable characters."""
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = ''.join(c for c in text if c.isprintable() or c == '\n')
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character-based chunks."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence boundary
        if end < len(text):
            last_period = max(chunk.rfind('. '), chunk.rfind('.\n'), chunk.rfind('? '))
            if last_period > chunk_size // 2:
                chunk = chunk[:last_period + 1]
                end = start + last_period + 1

        if chunk.strip():
            chunks.append(chunk.strip())

        start = end - overlap
        if start >= len(text):
            break

    return chunks


async def ingest_document(
    file_path: Path,
    document_id: str,
    filename: str,
    file_type: str,
) -> int:
    """
    Full ingestion pipeline. Returns the number of chunks stored.
    """
    from app.ai.rag.vector_store import get_vector_store

    logger.info("Ingesting document", document_id=document_id, filename=filename)
    start = time.monotonic()

    # Extract
    text = extract_text(file_path, file_type)
    if not text.strip():
        raise ValueError("Document produced no extractable text.")

    # Clean
    text = clean_text(text)

    # Chunk
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("Document produced no chunks after processing.")

    # Embed and store
    vector_store = get_vector_store()
    await vector_store.add_chunks(
        document_id=document_id,
        filename=filename,
        chunks=chunks,
    )

    elapsed = int((time.monotonic() - start) * 1000)
    logger.info(
        "Document ingested",
        document_id=document_id,
        chunks=len(chunks),
        elapsed_ms=elapsed,
    )
    return len(chunks)
