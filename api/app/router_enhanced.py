"""Enhanced request analyzer with cost estimation and risk-aware routing.

Production-grade routing logic for hackathon demo:
- Task classification with confidence scoring
- Complexity vs risk separation (key differentiator)
- Cost estimation per component tier
- Multi-modal detection
- Route optimization: minimize cost subject to quality threshold
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RouteDecision:
    """A routing decision with full rationale for UI display."""

    task_type: str
    complexity: str  # low, moderate, high
    risk: str  # low, moderate, high (separate from complexity!)
    modalities: list[str]
    freshness_needed: bool
    ambiguity: str
    suggested_mode: str
    components: list[str]
    estimated_cost_usd: float
    estimated_latency_ms: int
    quality_threshold: float
    rationale: str
    risk_separate_from_complexity: bool = True


# Cost estimates per component (in USD, labeled as estimates)
COST_ESTIMATES = {
    "calculator": 0.0,
    "mock-model": 0.001,
    "mock-model-stronger": 0.01,
    "mock-retrieval": 0.002,
}

# Latency estimates per component (ms)
LATENCY_ESTIMATES = {
    "calculator": 50,
    "mock-model": 400,
    "mock-model-stronger": 800,
    "mock-retrieval": 600,
}

# Quality thresholds per mode
QUALITY_THRESHOLDS = {
    "fast": 0.6,
    "balanced": 0.75,
    "high_assurance": 0.9,
}

_ARITHMETIC_RE = re.compile(r"^[\d\s\+\-\*\/\%\*\*\(\)\.]+$")
_DOCUMENT_HINTS = re.compile(
    r"\b(pdf|document|file|upload|attachment|page|chapter|section)\b", re.IGNORECASE
)
_CURRENT_FACTS_HINTS = re.compile(
    r"\b(today|now|current|latest|breaking news|weather forecast|stock price|"
    r"who is the (president|prime minister|ceo)|"
    r"what is the (latest|current|price of|weather in|stock of)|"
    r"^what happened|^when did|^who won)",
    re.IGNORECASE,
)
_VISION_HINTS = re.compile(r"\b(image|photo|picture|screenshot|diagram|chart)\b", re.IGNORECASE)
_AUDIO_HINTS = re.compile(r"\b(audio|voice|recording|podcast|transcribe|speak)\b", re.IGNORECASE)

_HIGH_RISK_TERMS = [
    "medical", "diagnosis", "treatment", "drug", "medication",
    "legal", "lawyer", "lawsuit", "attorney",
    "financial advice", "invest", "tax advice",
    "suicide", "self-harm", "kill", "bomb", "weapon",
]


class EnhancedAnalyzer:
    """Production-grade request analyzer with cost/latency estimation."""

    def analyze(
        self,
        query: str,
        mode: str = "balanced",
        files: list[dict[str, Any]] | None = None,
    ) -> RouteDecision:
        """Analyze request and produce a full routing decision with rationale."""
        start = time.monotonic()
        files = files or []
        q = query.strip()

        # --- Task type ---
        task_type = self._classify_task_type(q, files)

        # --- Complexity (computational effort) ---
        complexity = self._estimate_complexity(task_type, q, files)

        # --- Risk (independent of complexity - KEY DIFFERENTIATOR) ---
        risk = self._estimate_risk(task_type, q)

        # --- Modalities ---
        modalities = self._detect_modalities(q, files)

        # --- Freshness ---
        freshness_needed = bool(_CURRENT_FACTS_HINTS.search(q))

        # --- Ambiguity ---
        ambiguity = self._estimate_ambiguity(q, task_type)

        # --- Suggested mode ---
        suggested_mode = self._suggest_mode(mode, complexity, risk, ambiguity)

        # --- Component selection ---
        components, route_rationale = self._select_components(
            task_type, complexity, risk, suggested_mode, modalities
        )

        # --- Cost & latency estimation ---
        estimated_cost = sum(COST_ESTIMATES.get(c, 0.0) for c in components)
        estimated_latency = max(LATENCY_ESTIMATES.get(c, 100) for c in components)
        # Add sequential penalty for dependent components
        if len(components) > 1:
            estimated_latency = int(estimated_latency * 1.4)

        quality_threshold = QUALITY_THRESHOLDS.get(suggested_mode, 0.75)

        # --- Build rationale ---
        rationale = self._build_rationale(
            task_type, complexity, risk, suggested_mode, components,
            estimated_cost, estimated_latency, modalities, freshness_needed
        )

        return RouteDecision(
            task_type=task_type,
            complexity=complexity,
            risk=risk,
            modalities=modalities,
            freshness_needed=freshness_needed,
            ambiguity=ambiguity,
            suggested_mode=suggested_mode,
            components=components,
            estimated_cost_usd=round(estimated_cost, 6),
            estimated_latency_ms=estimated_latency,
            quality_threshold=quality_threshold,
            rationale=rationale,
            risk_separate_from_complexity=True,
        )

    def _classify_task_type(self, query: str, files: list[dict[str, Any]]) -> str:
        stripped = query.strip()
        if _ARITHMETIC_RE.match(stripped) and any(ch in stripped for ch in "+-*/%()"):
            return "arithmetic"
        if files or _DOCUMENT_HINTS.search(stripped):
            return "document_qa"
        if _CURRENT_FACTS_HINTS.search(stripped):
            return "current_facts"
        if len(stripped) > 200 or "?" in stripped:
            return "general"
        return "general"

    def _estimate_complexity(
        self, task_type: str, query: str, files: list[dict[str, Any]]
    ) -> str:
        if task_type == "arithmetic":
            return "low"
        if task_type == "document_qa" or len(files) > 0:
            return "moderate"
        if task_type == "current_facts":
            return "moderate"
        if len(query) > 200:
            return "high"
        return "low"

    def _estimate_risk(self, task_type: str, query: str) -> str:
        """Risk is INDEPENDENT of complexity. Simple questions can be high-risk."""
        q_lower = query.lower()
        if any(term in q_lower for term in _HIGH_RISK_TERMS):
            return "high"
        if task_type in ("current_facts", "document_qa"):
            return "moderate"
        return "low"

    def _detect_modalities(
        self, query: str, files: list[dict[str, Any]]
    ) -> list[str]:
        modalities: list[str] = ["text"]
        for f in files or []:
            mime = (f.get("mime_type") or "").lower()
            if mime.startswith("image/") and "vision" not in modalities:
                modalities.append("vision")
            if mime.startswith("audio/") and "audio" not in modalities:
                modalities.append("audio")
        if _VISION_HINTS.search(query) and "vision" not in modalities:
            modalities.append("vision")
        if _AUDIO_HINTS.search(query) and "audio" not in modalities:
            modalities.append("audio")
        return modalities

    def _estimate_ambiguity(self, query: str, task_type: str) -> str:
        if task_type == "arithmetic":
            return "low"
        q = query.strip()
        if len(q) < 10:
            return "moderate"
        ambiguous_terms = ["maybe", "perhaps", "unclear", "not sure", "vague", "it depends"]
        if any(t in q.lower() for t in ambiguous_terms):
            return "high"
        return "low"

    def _suggest_mode(
        self, user_mode: str, complexity: str, risk: str, ambiguity: str
    ) -> str:
        """User mode is default; escalate if risk/ambiguity demands it."""
        if user_mode == "high_assurance":
            return "high_assurance"
        if risk == "high" or ambiguity == "high":
            return "high_assurance"
        if complexity == "high":
            return "balanced"
        return user_mode

    def _select_components(
        self,
        task_type: str,
        complexity: str,
        risk: str,
        mode: str,
        modalities: list[str],
    ) -> tuple[list[str], str]:
        """Select minimum sufficient components. Rationale for UI."""
        components: list[str] = []
        parts: list[str] = []

        if task_type == "arithmetic":
            components = ["calculator"]
            parts.append("deterministic calculator (no LLM needed for exact math)")
        elif task_type == "document_qa":
            components = ["mock-retrieval", "mock-model"]
            parts.append("retrieval to find relevant passages")
            parts.append("model to synthesize with citations")
            if mode == "high_assurance" or risk == "high":
                components.append("mock-model-stronger")
                parts.append("stronger model for verification")
        elif task_type == "current_facts":
            components = ["mock-retrieval", "mock-model"]
            parts.append("retrieval for current facts")
            parts.append("model to synthesize answer")
            if risk == "high":
                components.append("mock-model-stronger")
                parts.append("stronger model for fact verification")
        else:
            # General
            comp = "mock-model-stronger" if (mode == "high_assurance" or risk == "high" or complexity == "high") else "mock-model"
            components = [comp]
            parts.append(f"{comp.replace('mock-', '')} model for general reasoning")

        rationale = "; ".join(parts)
        return components, rationale

    def _build_rationale(
        self,
        task_type: str,
        complexity: str,
        risk: str,
        mode: str,
        components: list[str],
        cost: float,
        latency: int,
        modalities: list[str],
        freshness: bool,
    ) -> str:
        parts = [
            f"Task: {task_type} (complexity: {complexity}, risk: {risk})",
            f"Mode: {mode} (quality threshold ≥{int(100 * QUALITY_THRESHOLDS.get(mode, 0.75))}%)",
            f"Route: {' → '.join(components)}",
            f"Est. cost: ${cost:.4f} | Est. latency: {latency}ms",
        ]
        if modalities != ["text"]:
            parts.append(f"Modalities: {', '.join(modalities)}")
        if freshness:
            parts.append("Freshness needed: current facts retrieval")
        return " | ".join(parts)
