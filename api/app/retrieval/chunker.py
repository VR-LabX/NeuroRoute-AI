"""Simple deterministic text chunking for retrieval.

Splits documents into overlapping chunks with character offsets for source
provenance. No external dependencies — pure Python.
"""

from dataclasses import dataclass
from typing import List, Optional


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


def chunk_document(
    document_id: str,
    title: str,
    content: str,
    url: Optional[str] = None,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[Dict]:
    """Chunk a full document and return serializable chunk dicts.

    Each chunk includes source metadata for citation/provenance.
    """
    chunks = chunk_text(content, document_id, chunk_size=chunk_size, overlap=overlap)
    return [
        {
            "chunk_id": c.chunk_id,
            "source_id": c.source_id,
            "source_title": title,
            "source_url": url,
            "text": c.text,
            "start_char": c.start_char,
            "end_char": c.end_char,
            "word_count": c.word_count,
        }
        for c in chunks
    ]
