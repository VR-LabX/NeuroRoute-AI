"""Keyword-based retrieval over an in-memory document index.

Scores chunks using term frequency (simple TF) and returns ranked results
with source URLs/timestamps for citation. No external dependencies.
"""

import math
import re
from typing import Any, Dict, List, Optional

from .chunker import Chunk, chunk_document

_TOKEN_RE = re.compile(r"\b\w+\b")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class KeywordRetriever:
    """In-memory keyword retriever.

    Indexes document chunks and returns top-k matches for a query using a
    simple TF-based scoring scheme. Results include source provenance.
    """

    def __init__(self) -> None:
        self._chunks: List[Chunk] = []
        self._sources: Dict[str, Dict[str, Any]] = {}
        self._doc_freqs: Dict[str, int] = {}  # term -> number of docs containing term
        self._indexed = False

    def add_document(
        self,
        document_id: str,
        title: str,
        content: str,
        url: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        """Add a document to the index."""
        chunk_dicts = chunk_document(document_id, title, content, url=url)
        for c in chunk_dicts:
            self._chunks.append(
                Chunk(
                    chunk_id=c["chunk_id"],
                    source_id=c["source_id"],
                    text=c["text"],
                    start_char=c["start_char"],
                    end_char=c["end_char"],
                    word_count=c["word_count"],
                )
            )
        self._sources[document_id] = {
            "title": title,
            "url": url,
            "timestamp": timestamp or "2026-12-01T00:00:00Z",
            "collection": "logs" if "log" in document_id.lower() else "docs",
        }
        self._indexed = False

    def _ensure_indexed(self) -> None:
        if self._indexed:
            return
        doc_terms: Dict[str, set] = {}
        for c in self._chunks:
            terms = set(_tokenize(c.text))
            for t in terms:
                doc_terms.setdefault(t, set()).add(c.source_id)
        self._doc_freqs = {t: len(s) for t, s in doc_terms.items()}
        self._indexed = True

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        collection: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve top-k chunks matching the query, optionally scoped by collection ('logs' | 'docs')."""
        import time

        start = time.monotonic()
        self._ensure_indexed()

        query_terms = _tokenize(query)
        candidate_chunks = (
            [
                c
                for c in self._chunks
                if self._sources.get(c.source_id, {}).get("collection") == collection
            ]
            if collection in ("logs", "docs")
            else self._chunks
        )
        if not query_terms or not candidate_chunks:
            return {
                "passages": [],
                "sources": [],
                "usage": {"passages_retrieved": 0},
                "provider": "mock",
                "model": "keyword-retrieval",
                "duration_ms": int((time.monotonic() - start) * 1000),
                "cost_basis": "estimated",
                "cost_usd": 0.0,
            }

        # Score each chunk: sum of TF * log(N/df) for query terms
        n_chunks = len(self._chunks)
        scored: List[tuple] = []
        for c in candidate_chunks:
            chunk_terms = _tokenize(c.text)
            chunk_len = max(len(chunk_terms), 1)
            score = 0.0
            for qt in query_terms:
                tf = chunk_terms.count(qt) / chunk_len
                df = self._doc_freqs.get(qt, 1)
                idf = math.log(n_chunks / df) + 1.0
                score += tf * idf
            if score > 0:
                scored.append((score, c))

        scored.sort(key=lambda x: -x[0])
        top = scored[:top_k]

        passages = []
        sources: Dict[str, Dict[str, Any]] = {}
        for score, chunk in top:
            src = self._sources.get(chunk.source_id, {})
            passages.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source_id": chunk.source_id,
                    "source_title": src.get("title", chunk.source_id),
                    "source_url": src.get("url"),
                    "snippet": chunk.text[:400],
                    "relevance_score": round(score, 4),
                }
            )
            sources[chunk.source_id] = {
                "source_id": chunk.source_id,
                "title": src.get("title", chunk.source_id),
                "url": src.get("url"),
                "timestamp": src.get("timestamp", "2026-12-01T00:00:00Z"),
            }

        duration_ms = int((time.monotonic() - start) * 1000)
        return {
            "passages": passages,
            "sources": list(sources.values()),
            "usage": {"passages_retrieved": len(passages)},
            "provider": "mock",
            "model": "keyword-retrieval",
            "duration_ms": duration_ms,
            "cost_basis": "estimated",
            "cost_usd": 0.0,
        }


    def clone_with_documents(self, extra_docs: List[Dict[str, Any]]) -> "KeywordRetriever":
        """Create a per-run retriever clone containing default docs + extra uploaded docs."""
        cloned = KeywordRetriever()
        cloned._chunks = list(self._chunks)
        cloned._sources = dict(self._sources)
        cloned._indexed = False
        for doc in extra_docs or []:
            content = doc.get("content", "")
            if not content:
                continue
            cloned.add_document(
                document_id=doc["document_id"],
                title=doc.get("title", doc["document_id"]),
                content=content,
                url=doc.get("url"),
                timestamp=doc.get("timestamp"),
            )
        return cloned


# Default retriever instance — populated with canned knowledge base
default_retriever = KeywordRetriever()

_DEFAULT_DOCS = [
    (
        "neuroscience_intro",
        "Introduction to Neuroscience",
        "https://example.org/neuroscience-intro",
        "Neuroscience is the scientific study of the nervous system. "
        "It combines biology, chemistry, and physics to understand "
        "how neurons communicate and how the brain produces behavior. "
        "The field encompasses molecular, cellular, developmental, "
        "functional, and computational approaches to understanding "
        "the brain and nervous system.",
    ),
    (
        "neurons_synapses",
        "Neurons and Synapses",
        "https://example.org/neurons-synapses",
        "Neurons transmit signals via electrical impulses called "
        "action potentials. Communication between neurons occurs "
        "at synapses through neurotransmitter release. A typical "
        "neuron has dendrites that receive signals, a cell body, "
        "and an axon that transmits signals to other neurons.",
    ),
    (
        "ai_inference",
        "AI Inference Basics",
        "https://example.org/ai-inference",
        "AI inference is the process of running a trained model "
        "to make predictions on new data. Adaptive inference routes "
        "different inputs to different computational paths based on "
        "complexity, risk, and budget constraints.",
    ),
    (
        "quantum_computing",
        "Quantum Computing Overview",
        "https://example.org/quantum-computing",
        "Quantum computing uses quantum-mechanical phenomena such as "
        "superposition and entanglement to perform computation. "
        "Unlike classical bits that hold 0 or 1, qubits exist in "
        "coherent superpositions enabling specialized quantum algorithms.",
    ),
    (
        "neuroroute_architecture",
        "NeuroRoute Adaptive Inference Architecture",
        "https://example.org/neuroroute-architecture",
        "NeuroRoute is a self-optimizing AI inference architecture that "
        "estimates complexity and risk separately, generates a bounded DAG "
        "of tools, retrieval, multimodal processors, and model tiers, "
        "verifies evidence, and performs bounded recovery or abstention.",
    ),
    (
        "prod_error_logs",
        "Application Error Logs (Production)",
        "https://logs.internal/api-gateway/2026-12-01",
        "2026-12-01T10:14:22Z ERROR db.pool: ConnectionTimeoutError after 5000ms "
        "acquiring PostgreSQL connection from pool (active=50/50, waiting=19). "
        "Upstream request /api/orders failed with HTTP 503.",
    ),
    (
        "db_connection_docs",
        "PostgreSQL Connection Pool Runbook",
        "https://docs.internal/runbooks/db-pool-exhaustion",
        "Root cause for ConnectionTimeoutError with active=50/50 is connection pool exhaustion "
        "under burst traffic or unclosed transactions. Recommended fix: verify idle_in_transaction "
        "timeout, enable PgBouncer transaction pooling, and increase max_pool_size safely.",
    ),
]

for doc_id, title, url, content in _DEFAULT_DOCS:
    default_retriever.add_document(doc_id, title, content, url=url)
