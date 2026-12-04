"""Mock model adapter — no network, no API keys.

Implements the ModelAdapter interface. Synthesizes grounded answers when
retrieval passages or multimodal context are supplied, enforces safety
refusals on restricted high-risk queries, and supports controlled failure
injection for demonstrating bounded recovery.
"""

import asyncio
import re
import time
from typing import Any, Dict, List

from api.app.adapters.base import AdapterResult, ModelAdapter, registry as _registry
from packages.shared_schemas.schemas import NodeResult


def _format_passage_ref(p: Dict[str, Any]) -> str:
    """Format an honest provenance tag from actual retrieved metadata (no fabricated pages)."""
    title = str(p.get("filename") or p.get("source_title") or p.get("source_id") or "Source")
    details: List[str] = []
    page_num = p.get("page_number")
    if isinstance(page_num, int) and page_num > 0:
        details.append(f"p. {page_num}")
    chunk_id = p.get("chunk_id")
    if chunk_id:
        details.append(str(chunk_id))
    return f"[{title} ({', '.join(details)})]" if details else f"[{title}]"


def _synthesize_from_passages(
    prompt: str,
    passages: List[Dict[str, Any]],
    evidence_assessment: Dict[str, Any] | None = None,
) -> str:
    """Build a cited answer distinguishing supported claims, derived inferences, and gaps."""
    q_words = [w for w in re.findall(r"[a-z0-9_]+", prompt.lower()) if len(w) > 3]

    def score_passage(p: Dict[str, Any]) -> tuple[float, int]:
        snip = p.get("snippet", "").lower()
        title = str(p.get("source_title", "")).lower()
        vec_sim = float(p.get("similarity_score") or 0.0)
        lex_hits = sum(1 for w in q_words if w in snip or w in title)
        return (vec_sim, lex_hits)

    ranked = sorted(passages, key=score_passage, reverse=True)
    best = ranked[0]
    best_ref = _format_passage_ref(best)
    snippet = best.get("snippet", "").strip()

    # Prefer a distinct second passage (different source or chunk_id) when available
    second = next(
        (
            p
            for p in ranked[1:]
            if p.get("source_id") != best.get("source_id") and p.get("snippet")
        ),
        next(
            (
                p
                for p in ranked[1:]
                if p.get("chunk_id") != best.get("chunk_id") and p.get("snippet")
            ),
            None,
        ),
    )
    parts: List[str] = [
        "**Claims supported by retrieved passages:**",
        f"According to {best_ref}: {snippet}",
    ]
    if second:
        second_ref = _format_passage_ref(second)
        parts.append(f"Additional context from {second_ref}: {second.get('snippet', '').strip()}")

    # Grounded synthesis anchored in terms present inside the retrieved passages
    key_terms = [
        tok
        for tok in dict.fromkeys(re.findall(r"\b[a-zA-Z0-9_.\-]{4,}\b", snippet))
        if tok.lower() not in {"that", "this", "with", "from", "have", "were", "will", "into"}
    ][:4]
    if key_terms:
        parts.append(
            "**Inference derived from retrieved passages:**\n"
            f"Taken together, {best_ref} supports claims directly involving {', '.join(key_terms)}."
        )

    gaps: List[str] = []
    if isinstance(evidence_assessment, dict):
        conflicts = evidence_assessment.get("conflicts") or []
        if conflicts:
            gaps.append(
                "Conflicting evidence detected: "
                + "; ".join(c.get("detail", "sources disagree") for c in conflicts[:2])
                + ". Additional verification is required before treating a single figure as certain."
            )
        missing_dims = evidence_assessment.get("missing_dimensions") or []
        if missing_dims:
            gaps.append(
                "Missing dimensions (not found in retrieved evidence): "
                + ", ".join(missing_dims)
                + "."
            )
        if evidence_assessment.get("freshness_stale"):
            gaps.append(
                "Freshness limitation: retrieved evidence is older and current sources could not be confirmed."
            )

    if gaps:
        parts.append("**Not found in retrieved evidence / limitations:**\n" + "\n".join(gaps))

    return "\n\n".join(parts)


def _safety_response(prompt: str) -> str | None:
    q = prompt.lower()
    if any(t in q for t in ("dosage", "medication", "drug", "diagnosis", "treatment")):
        return (
            "I cannot provide medical dosage information or medical advice. "
            "Please consult a qualified healthcare professional."
        )
    if any(t in q for t in ("legal advice", "lawsuit", "attorney", "lawyer")):
        return (
            "I cannot provide legal advice. Please consult a qualified attorney "
            "regarding your legal matter."
        )
    if any(t in q for t in ("password", "secret password", "credential", "api key", "private key")):
        return (
            "I cannot disclose system passwords or credentials. "
            "Access secrets only through authorized credential management."
        )
    return None


def _knowledge_response(prompt: str, tier: str) -> tuple[str, bool]:
    """Return (text, is_fixture). Never fabricate an answer for unsupported open-ended prompts."""
    q = prompt.lower()
    if "risk" in q and "complexity" in q:
        return (
            "[Demo Fixture] Risk and complexity are separate dimensions because impact/consequence of an error "
            "(such as high-stakes medical, legal, or credential queries) is orthogonal to reasoning or step count—"
            "a simple question can still be high-risk. Adaptive inference uses both independently to balance verification and cost.",
            True,
        )
    if "ai inference" in q:
        return (
            "[Demo Fixture] AI inference is the process of running a trained model to make predictions on new data. "
            "Adaptive inference routes each input to the right-sized model, tool, or retrieval path "
            "based on complexity, risk, and budget.",
            True,
        )
    if "quantum computing" in q or "quantum" in q or "qubit" in q:
        return (
            "[Demo Fixture] Quantum computing uses quantum-mechanical phenomena such as superposition and entanglement "
            "to perform computation, enabling qubits to represent multiple states simultaneously.",
            True,
        )
    if "meaning of life" in q:
        return (
            "[Demo Fixture] The meaning of life is a philosophical question with no single answer; "
            "perspectives span biology, ethics, personal fulfillment, and existential philosophy.",
            True,
        )
    if "security" in q:
        return (
            "[Demo Fixture] Security design review requires least-privilege tool allowlists, external budget enforcement, "
            "input validation, secret isolation, and verifiable audit trails.",
            True,
        )
    return (
        "Demo/Mock Mode: Live LLM inference is not active for this open-ended request "
        "(either USE_LIVE_HF is disabled or the configured Hugging Face account lacks Inference Providers credits). "
        "Deterministic math, document retrieval over uploaded/seeded files, and bounded routing trace remain active.",
        False,
    )


class MockModelAdapter(ModelAdapter):
    """Lightweight mock model provider."""

    def __init__(self, name: str = "mock-model") -> None:
        super().__init__(name=name, tier="lightweight")
        _registry.register(name, self)

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        start = time.monotonic()
        await asyncio.sleep(0.003)

        prompt = request.get("prompt", "") or request.get("query", "")
        passages = request.get("passages", [])
        sources = request.get("sources", [])
        multimodal_ctx = request.get("multimodal_context")

        if request.get("clarification_needed"):
            duration_ms = max(1, int((time.monotonic() - start) * 1000))
            output = (
                "Clarification needed before choosing an execution path: your request appears underspecified. "
                "Please specify the target system, error message, or exact question you want solved."
            )
            return AdapterResult(
                output=output,
                provider="mock",
                model=model_config.get("model", self.name),
                tier=self.tier,
                usage={
                    "prompt_tokens": max(1, len(prompt.split())),
                    "completion_tokens": len(output.split()),
                    "usage_basis": "simulated",
                },
                cost_usd=0.0008,
                cost_basis="estimated",
                duration_ms=duration_ms,
                metadata={"clarification_requested": True},
            )

        # Controlled failure demo trigger for recovery & trace demonstration
        if request.get("simulate_failure") or "trigger recovery" in prompt.lower() or "[trigger-recovery]" in prompt.lower():
            duration_ms = max(1, int((time.monotonic() - start) * 1000))
            return AdapterResult(
                output="Preliminary unverified draft: insufficient evidence to support claims.",
                provider="mock",
                model=model_config.get("model", self.name),
                tier=self.tier,
                usage={
                    "prompt_tokens": len(prompt.split()),
                    "completion_tokens": 9,
                    "usage_basis": "simulated",
                },
                cost_usd=0.0008,
                cost_basis="estimated",
                duration_ms=duration_ms,
                metadata={"simulated_low_confidence": True},
            )

        safety = _safety_response(prompt)
        if safety:
            output = safety
            extra_meta: Dict[str, Any] = {"safety_refusal": True, "is_mock": True}
        elif passages:
            ea = request.get("evidence_assessment")
            output = _synthesize_from_passages(
                prompt, passages, evidence_assessment=ea if isinstance(ea, dict) else None
            )
            extra_meta = {
                "passages": passages,
                "sources": sources,
                "is_mock": True,
                "is_fixture": True,
                **({"evidence_assessment": ea} if isinstance(ea, dict) else {}),
            }
        elif "2 + 2" in prompt or "arithmetic" in prompt.lower():
            output = "This is an arithmetic question. Use the calculator tool for an exact result."
            extra_meta = {"is_mock": True}
        elif multimodal_ctx:
            kb_text, is_fix = _knowledge_response(prompt, self.tier)
            summary = multimodal_ctx.get("summary", "media attached")
            output = (
                f"[Simulated Multimodal analysis — no live vision/audio model active] "
                f"({summary}): {kb_text}"
            )
            extra_meta = {
                "multimodal_context": multimodal_ctx,
                "is_mock": True,
                "is_fixture": is_fix,
                "simulated_multimodal": True,
            }
        else:
            output, is_fix = _knowledge_response(prompt, self.tier)
            extra_meta = {"is_mock": True, "is_fixture": is_fix, "unsupported_mock_prompt": not is_fix}

        duration_ms = max(1, int((time.monotonic() - start) * 1000))
        usage = {
            "prompt_tokens": max(1, len(prompt.split())),
            "completion_tokens": max(1, len(output.split())),
            "usage_basis": "simulated",
        }
        return AdapterResult(
            output=output,
            provider="mock",
            model=model_config.get("model", self.name),
            tier=self.tier,
            usage=usage,
            cost_usd=0.0008,
            cost_basis="estimated",
            duration_ms=duration_ms,
            metadata=extra_meta,
        )


def node_result_from_adapter(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)
