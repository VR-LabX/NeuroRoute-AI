"""Simple deterministic text chunking for retrieval.

Splits documents into overlapping chunks with character offsets for source
provenance. No external dependencies — pure Python.
"""

from dataclasses import dataclass
import hashlib
import re
from typing import Any, Dict, List, Optional


@dataclass
class Chunk:
    """A text chunk with source metadata."""

    chunk_id: str
    source_id: str
    text: str
    start_char: int
    end_char: int
    word_count: int


def chunk_text(
    text: str,
    source_id: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[Chunk]:
    """Split text into overlapping chunks.

    Args:
        text: The document text to chunk.
        source_id: Identifier for the source document.
        chunk_size: Target characters per chunk.
        overlap: Characters to overlap between consecutive chunks.

    Returns:
        List of Chunk objects with character offsets.
    """
    if not text.strip():
        return []

    chunks: List[Chunk] = []
    start = 0
    index = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Try to end at a sentence or word boundary
        if end < text_len:
            # Look for sentence boundary near the end
            for sep in (". ", "! ", "? ", "\n\n", "\n"):
                idx = text.rfind(sep, start, end)
                if idx != -1 and idx > start + chunk_size // 2:
                    end = idx + len(sep)
                    break

        chunk_text_val = text[start:end].strip()
        if chunk_text_val:
            chunks.append(
                Chunk(
                    chunk_id=f"{source_id}-chunk-{index}",
                    source_id=source_id,
                    text=chunk_text_val,
                    start_char=start,
                    end_char=end,
                    word_count=len(chunk_text_val.split()),
                )
            )
            index += 1

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def normalize_document_text(text: str) -> str:
    """Normalize line endings and whitespace while preserving paragraph breaks."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def compute_content_hash(text: str) -> str:
    """Return a stable SHA-256 hex digest for normalized document/chunk text."""
    return hashlib.sha256(normalize_document_text(text).encode("utf-8")).hexdigest()


def chunk_document(
    document_id: str,
    title: str,
    content: str,
    url: Optional[str] = None,
    chunk_size: int = 500,
    overlap: int = 50,
    *,
    filename: Optional[str] = None,
    pages: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Chunk a document (or extracted pages) and return serializable chunk dicts.

    Each chunk includes source metadata, chunk position, content hash, and
    optional 1-based page number for citation/provenance.
    """
    safe_overlap = max(0, min(overlap, max(chunk_size - 1, 0)))
    display_name = filename or title
    out: List[Dict[str, Any]] = []

    if pages:
        pos = 0
        for page_entry in pages:
            page_num = page_entry.get("page_number")
            page_text = normalize_document_text(str(page_entry.get("text") or ""))
            if not page_text:
                continue
            page_chunks = chunk_text(
                page_text, document_id, chunk_size=chunk_size, overlap=safe_overlap
            )
            for c in page_chunks:
                chunk_id = f"{document_id}-chunk-{pos}"
                out.append(
                    {
                        "chunk_id": chunk_id,
                        "source_id": document_id,
                        "source_title": title,
                        "filename": display_name,
                        "source_url": url,
                        "page_number": int(page_num) if page_num is not None else None,
                        "chunk_position": pos,
                        "text": c.text,
                        "content_hash": compute_content_hash(c.text),
                        "start_char": c.start_char,
                        "end_char": c.end_char,
                        "word_count": c.word_count,
                    }
                )
                pos += 1
        if out:
            return out

    normalized = normalize_document_text(content)
    chunks = chunk_text(normalized, document_id, chunk_size=chunk_size, overlap=safe_overlap)
    return [
        {
            "chunk_id": c.chunk_id,
            "source_id": c.source_id,
            "source_title": title,
            "filename": display_name,
            "source_url": url,
            "page_number": None,
            "chunk_position": idx,
            "text": c.text,
            "content_hash": compute_content_hash(c.text),
            "start_char": c.start_char,
            "end_char": c.end_char,
            "word_count": c.word_count,
        }
        for idx, c in enumerate(chunks)
    ]
