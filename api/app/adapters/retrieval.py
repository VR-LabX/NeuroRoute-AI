"""Retrieval adapter — wraps the keyword retriever as a ModelAdapter.

Returns passages with source URLs/timestamps for citation. Implements the
ModelAdapter interface so retrieval is a first-class component in the graph.
"""

import time
from typing import Any, Dict

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as _registry
from api.app.retrieval.keyword import default_retriever
from packages.shared_schemas.schemas import NodeResult


class RetrievalAdapter(ModelAdapter):
    """Retrieval provider backed by keyword search over an in-memory index."""

    def __init__(self, name: str = "mock-retrieval") -> None:
        super().__init__(name=name, tier="lightweight")
        _registry.register(name, self)

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        """Retrieve passages for a query.

        request: {"query": str, ...}
        model_config: {"model": str, ...}
        """
        start = time.monotonic()
        query = request.get("query", "")
        top_k = request.get("top_k", 3)

        result = default_retriever.retrieve(query, top_k=top_k)

        # Build a synthesized text output from retrieved passages
        passages = result.get("passages", [])
        if passages:
            parts = []
            for p in passages:
                parts.append(f"[{p['source_title']}] {p['snippet']}")
            output = "\n\n".join(parts)
        else:
            output = "No relevant passages found."

        duration_ms = result.get("duration_ms", int((time.monotonic() - start) * 1000))
        return AdapterResult(
            output=output,
            provider=result.get("provider", "mock"),
            model=result.get("model", self.name),
            tier=self.tier,
            usage=result.get("usage", {}),
            cost_usd=result.get("cost_usd", 0.0),
            cost_basis=result.get("cost_basis", "estimated"),
            duration_ms=duration_ms,
            metadata={
                "passages": passages,
                "sources": result.get("sources", []),
                "passages_retrieved": len(passages),
            },
        )


def node_result_from_retrieval(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)
