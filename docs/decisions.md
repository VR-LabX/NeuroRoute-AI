# NeuroRoute Architecture Decision Records (ADRs)

## ADR-001: Separate Task Risk from Computational Complexity
- **Decision:** Model `risk` (`low`, `moderate`, `high`) independently of `complexity` (`low`, `moderate`, `high`) in `RequestAnalyzer`.
- **Rationale:** Short, syntactically simple questions (e.g., medical dosage or legal advice) have low complexity but high risk. Treating them identically would under-verify dangerous answers. High-risk queries trigger `high_assurance` verification regardless of length.

## ADR-002: Enforce Hard Bounds & Permissions Outside the LLM
- **Decision:** `GraphValidator` and `EscalationController` enforce tool allowlists, max node count (`10`), max depth (`5`), timeouts (`30000ms`), and cost caps (`$1.00`) purely in deterministic Python code.
- **Rationale:** Prompt-injected or hallucinated model outputs must never grant unapproved tools, infinite loops, or unbounded spend.

## ADR-003: Evidence-Based Verification Over Self-Reported Confidence
- **Decision:** `Verifier` and `ConfidenceChecker` derive confidence from observable signals (arithmetic re-computation, retrieved source provenance, passage keyword grounding, independent verifier node verdict) rather than LLM self-reported probabilities.
- **Rationale:** Uncalibrated self-reported scores mislead users. Observable evidence status and explicit limitations keep failure modes transparent.

## ADR-004: Swappable Provider-Neutral Adapter Registry
- **Decision:** All model, retrieval, multimodal, and verification providers implement `ModelAdapter.generate(request, model_config) -> AdapterResult`. Hugging Face is registered as an optional adapter (`hf-model`) rather than the graph orchestrator.
- **Rationale:** Enables zero-key local demo execution with mock/deterministic adapters while allowing seamless substitution of hosted or open-weight providers.
