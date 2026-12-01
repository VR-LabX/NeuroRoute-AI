"""Mock retrieval adapter — no network, no API keys.

Returns canned document passages with source provenance. Used to satisfy the
'retrieval' computational component for document-grounded questions.
"""

import time
from typing import Any, Dict

from packages.shared_schemas.schemas import NodeResult


class MockRetrievalAdapter:
    """Mock retrieval provider.

    retrieve(query, config) -> (passages, sources, usage, metadata)
    """

    def __init__(self, name: str = "mock-retrieval"):
        self.name = name

        # Canned knowledge base: source_id -> (title, url, content)
        self._kb: Dict[str, Dict[str, str]] = {
            "src_neuroscience_1": {
                "title": "Introduction to Neuroscience",
                "url": "https://example.org/neuroscience-intro",
                "content": "Neuroscience is the scientific study of the nervous system. "
                           "It combines biology, chemistry, and physics to understand "
                           "how neurons communicate and how the brain produces behavior.",
            },
            "src_neuroscience_2": {
                "title": "Neurons and Synapses",
                "url": "https://example.org/neurons-synapses",
                "content": "Neurons transmit signals via electrical impulses called "
                           "action potentials. Communication between neurons occurs "
                           "at synapses through neurotransmitter release.",
            },
            "src_ai_1": {
                "title": "AI Inference Basics",
                "url": "https://example.org/ai-inference",
                "content": "AI inference is the process of running a trained model "
                           "to make predictions on new data. Adaptive inference routes "
                           "different inputs to different computational paths.",
            },
        }

    async def retrieve(
        self,
        query: str,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Retrieve relevant passages for a query.

        Returns passages with source URLs/timestamps for citation.
        """
        start = time.monotonic()
        q_lower = query.lower()

        matches = []
        for src_id, src in self._kb.items():
            score = 0
            content_lower = src["content"].lower()
            title_lower = src["title"].lower()
            for term in q_lower.split():
                if term in content_lower:
                    score += 1
                if term in title_lower:
                    score += 2
            if score > 0:
                matches.append((score, src_id, src))

        matches.sort(key=lambda x: -x[0])
        top = matches[:3]

        passages = []
        sources = []
        for score, src_id, src in top:
            passages.append(
                {
                    "source_id": src_id,
                    "title": src["title"],
                    "url": src["url"],
                    "snippet": src["content"][:200],
                    "relevance_score": score,
                }
            )
            sources.append(
                {
                    "source_id": src_id,
                    "title": src["title"],
                    "url": src["url"],
                    "timestamp": "2026-12-01T00:00:00Z",
                }
            )

        duration_ms = int((time.monotonic() - start) * 1000)
        return {
            "passages": passages,
            "sources": sources,
            "usage": {"passages_retrieved": len(passages)},
            "provider": "mock",
            "model": self.name,
            "duration_ms": duration_ms,
            "cost_basis": "estimated",
            "cost_usd": 0.0,
        }


def node_result_from_retrieval(node_id: str, adapter_result: Dict[str, Any]) -> NodeResult:
    return NodeResult(
        node_id=node_id,
        status="completed",
        output={
            "passages": adapter_result["passages"],
            "sources": adapter_result["sources"],
        },
        duration_ms=adapter_result.get("duration_ms", 0),
        provider=adapter_result.get("provider", "mock"),
        usage=adapter_result.get("usage"),
        cost_basis=adapter_result.get("cost_basis", "estimated"),
        cost_usd=adapter_result.get("cost_usd", 0.0),
    )
