"""Retrieval adapter — wraps the keyword retriever as a ModelAdapter.

Returns passages with source URLs/timestamps for citation. Implements the
ModelAdapter interface so retrieval is a first-class component in the graph.
"""

import asyncio
import time
from typing import Any, Dict

from api.app.adapters.base import AdapterResult, ComponentSpec, ModelAdapter, registry as _registry
from api.app.retrieval.keyword import default_retriever
from packages.shared_schemas.schemas import NodeResult, ResearchEvidenceContract


class RetrievalAdapter(ModelAdapter):
    """Retrieval provider backed by keyword search over an in-memory index."""

    def __init__(self, name: str = "mock-retrieval") -> None:
        super().__init__(name=name, tier="lightweight")
        _registry.register(name, self)

    def describe(self) -> ComponentSpec:
        return ComponentSpec(
            component_id=self.name,
            component_type="retrieval",
            capabilities=["keyword_tfidf_retrieval", "uploaded_doc_search", "source_provenance"],
            input_schema={"query": "str", "collection": "optional[logs|docs]", "uploaded_docs": "list[dict]"},
            output_schema={"text": "str", "passages": "list[dict]", "sources": "list[dict]"},
            provider="mock",
            model="keyword-tf-idf-v1",
            tier=self.tier,
            available=True,
            is_mock=True,
            timeout_ms=8000,
            max_retries=1,
            estimated_cost_usd=0.0015,
            estimated_latency_ms=250,
        )

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        """Retrieve passages for a query.

        request: {"query": str, "uploaded_docs": list[dict], ...}
        model_config: {"model": str, ...}
        """
        start = time.monotonic()
        await asyncio.sleep(0.006)
        query = request.get("query", "") or request.get("prompt", "")
        top_k = request.get("top_k", 3)
        collection = request.get("collection")
        uploaded_docs = request.get("uploaded_docs") or []

        if uploaded_docs:
            from api.app.retrieval.keyword import KeywordRetriever

            uploaded_retriever = KeywordRetriever()
            for doc in uploaded_docs:
                content = doc.get("content", "")
                if not content:
                    continue
                uploaded_retriever.add_document(
                    document_id=doc["document_id"],
                    title=doc.get("title", doc["document_id"]),
                    content=content,
                    url=doc.get("url"),
                    timestamp=doc.get("timestamp"),
                )
            result = uploaded_retriever.retrieve(query, top_k=top_k, collection=collection)
            passages = list(result.get("passages", []))
            sources = list(result.get("sources", []))
            if not passages:
                # Surface top snippet of uploaded document directly when keywords miss
                for doc in uploaded_docs[:top_k]:
                    snippet = (doc.get("content") or "")[:200]
                    if snippet:
                        passages.append(
                            {
                                "chunk_id": f"{doc['document_id']}-chunk-0",
                                "source_id": doc["document_id"],
                                "source_title": doc.get("title", doc["document_id"]),
                                "source_url": doc.get("url"),
                                "snippet": snippet,
                                "relevance_score": 0.5,
                            }
                        )
                        sources.append(
                            {
                                "source_id": doc["document_id"],
                                "title": doc.get("title", doc["document_id"]),
                                "url": doc.get("url"),
                                "timestamp": "2026-12-01T00:00:00Z",
                            }
                        )
        else:
            result = default_retriever.retrieve(query, top_k=top_k, collection=collection)
            passages = list(result.get("passages", []))
            sources = list(result.get("sources", []))

        if passages:
            parts = [f"[{p['source_title']}] {p['snippet']}" for p in passages]
            output = "\n\n".join(parts)
        else:
            output = "No relevant passages found."

        coverage = "sufficient" if len(passages) >= 2 or (uploaded_docs and passages) else ("partial" if len(passages) == 1 else "empty")
        findings = ResearchEvidenceContract(
            passages=passages,
            sources=sources,
            coverage=coverage,  # type: ignore[arg-type]
            live_web_search_executed=False,
            collection=collection,
        )

        duration_ms = max(result.get("duration_ms", 0), int((time.monotonic() - start) * 1000))
        return AdapterResult(
            output=output,
            provider=result.get("provider", "mock"),
            model=result.get("model", self.name),
            tier=self.tier,
            usage={"passages_retrieved": len(passages)},
            cost_usd=0.0015,
            cost_basis="estimated",
            duration_ms=duration_ms,
            metadata={
                "role": "research",
                "passages": passages,
                "sources": sources,
                "passages_retrieved": len(passages),
                "research_coverage": coverage,
                "live_web_search_executed": False,
                "research_findings": findings.model_dump(),
            },
        )


def node_result_from_retrieval(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)
