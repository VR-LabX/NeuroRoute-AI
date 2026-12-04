"""Tests for the text chunker."""

from api.app.retrieval.chunker import chunk_document, chunk_text


def test_chunk_text_basic():
    chunks = chunk_text("Hello world. This is a test.", source_id="doc1", chunk_size=10, overlap=2)
    assert len(chunks) > 0
    assert all(c.source_id == "doc1" for c in chunks)
    assert all(c.text.strip() for c in chunks)


def test_chunk_text_empty():
    chunks = chunk_text("", source_id="doc1")
    assert chunks == []


def test_chunk_document_returns_dicts():
    docs = chunk_document(
        document_id="doc1",
        title="Test Doc",
        content="This is a test document. " * 20,
        url="https://example.com/doc1",
    )
    assert len(docs) > 0
    for d in docs:
        assert "chunk_id" in d
        assert "source_id" in d
        assert "source_title" in d
        assert "source_url" in d
        assert "text" in d
        assert d["source_title"] == "Test Doc"
        assert d["source_url"] == "https://example.com/doc1"


def test_chunk_overlap():
    """Chunks should overlap by the specified amount."""
    text = "A" * 200
    chunks = chunk_text(text, source_id="doc1", chunk_size=50, overlap=10)
    assert len(chunks) > 1
    # Consecutive chunks should have overlapping character ranges
    for i in range(len(chunks) - 1):
        assert chunks[i].end_char > chunks[i + 1].start_char


def test_chunk_document_type_hints_resolve():
    """Type annotations in chunker must resolve via typing.get_type_hints."""
    import typing

    hints = typing.get_type_hints(chunk_document)
    assert "return" in hints
