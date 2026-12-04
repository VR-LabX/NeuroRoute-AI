"""Tests for the default semantic vector retriever."""

import tempfile

from api.app.retrieval.vector_store import VectorDocumentStore


def test_retriever_returns_passages(tmp_path):
    store = VectorDocumentStore(persist_dir=str(tmp_path), seed_default_kb=True)
    try:
        result = store.retrieve("neurons synapses", top_k=3)
        assert "passages" in result
        assert "sources" in result
        assert "usage" in result
        assert result["provider"] == "chromadb"
        assert result["usage"]["passages_retrieved"] > 0
    finally:
        store.close()


def test_retriever_includes_source_provenance(tmp_path):
    store = VectorDocumentStore(persist_dir=str(tmp_path), seed_default_kb=True)
    try:
        result = store.retrieve("neuroscience", top_k=3)
        assert len(result["sources"]) > 0
        for source in result["sources"]:
            assert "source_id" in source
            assert "title" in source
            assert "url" in source
            assert "timestamp" in source
            assert "chunk_ids" in source
    finally:
        store.close()


def test_retriever_empty_query(tmp_path):
    store = VectorDocumentStore(persist_dir=str(tmp_path), seed_default_kb=True)
    try:
        result = store.retrieve("", top_k=3)
        assert result["passages"] == []
        assert result["sources"] == []
        assert result.get("empty_query") is True
    finally:
        store.close()


def test_retriever_ranks_by_similarity(tmp_path):
    store = VectorDocumentStore(persist_dir=str(tmp_path), seed_default_kb=True)
    try:
        result = store.retrieve("neuron action potential synapse", top_k=3)
        passages = result["passages"]
        assert len(passages) > 0
        for i in range(len(passages) - 1):
            assert passages[i]["similarity_score"] >= passages[i + 1]["similarity_score"]
        assert all(p["score_is_calibrated_probability"] is False for p in passages)
    finally:
        store.close()


def test_retriever_top_k_limit(tmp_path):
    store = VectorDocumentStore(persist_dir=str(tmp_path), seed_default_kb=True)
    try:
        result = store.retrieve("neuron", top_k=1)
        assert len(result["passages"]) <= 1
    finally:
        store.close()


def test_custom_vector_store(tmp_path):
    store = VectorDocumentStore(persist_dir=str(tmp_path), seed_default_kb=False)
    try:
        store.ingest_document(
            document_id="doc1",
            title="Test Doc",
            content="The quick brown fox jumps over the lazy dog.",
            url="http://example.com/1",
        )
        result = store.retrieve("agile canine leaping over a sleeping hound", top_k=3)
        assert result["usage"]["passages_retrieved"] == 1
        assert result["sources"][0]["title"] == "Test Doc"
    finally:
        store.close()
