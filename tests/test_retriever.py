"""Tests for the keyword retriever."""

import pytest

from api.app.retrieval.keyword import default_retriever, KeywordRetriever


def test_retriever_returns_passages():
    result = default_retriever.retrieve("neurons synapses", top_k=3)
    assert "passages" in result
    assert "sources" in result
    assert "usage" in result
    assert result["usage"]["passages_retrieved"] > 0


def test_retriever_includes_source_provenance():
    result = default_retriever.retrieve("neuroscience", top_k=3)
    for source in result["sources"]:
        assert "source_id" in source
        assert "title" in source
        assert "url" in source
        assert "timestamp" in source


def test_retriever_empty_query():
    result = default_retriever.retrieve("", top_k=3)
    assert result["passages"] == []
    assert result["sources"] == []


def test_retriever_ranks_by_relevance():
    result = default_retriever.retrieve("neuron action potential synapse", top_k=3)
    passages = result["passages"]
    assert len(passages) > 0
    # First result should have highest relevance score
    for i in range(len(passages) - 1):
        assert passages[i]["relevance_score"] >= passages[i + 1]["relevance_score"]


def test_retriever_top_k_limit():
    result = default_retriever.retrieve("neuron", top_k=1)
    assert len(result["passages"]) <= 1


def test_custom_retriever():
    r = KeywordRetriever()
    r.add_document(
        "doc1", "Test Doc", "The quick brown fox jumps over the lazy dog.", url="http://example.com/1"
    )
    result = r.retrieve("quick brown fox", top_k=3)
    assert result["usage"]["passages_retrieved"] == 1
    assert result["sources"][0]["title"] == "Test Doc"
