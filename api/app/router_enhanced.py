"""Enhanced request analyzer with cost estimation, constraints, and risk-aware routing.

Routing logic:
- Task classification with extracted arithmetic expression support
- Complexity vs risk separation (independent dimensions)
- Multimodal (vision/audio) & freshness detection
- Constrained route optimization: minimize cost subject to quality threshold,
  max_cost_usd, latency_target_ms, and allowed_tools
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, List, Optional

from api.app.adapters.base import registry as adapter_registry
from api.app.analyzer import RequestAnalyzer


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
    evidence_required: str = "low"
    clarification_needed: bool = False
    extracted_expression: Optional[str] = None
    is_comparison: bool = False
    target_entities: list[str] = field(default_factory=list)
    required_dimensions: list[str] = field(default_factory=list)
    deliverable_type: str = "general"
    required_capabilities: list[str] = field(default_factory=list)
    budget_summary: dict[str, Any] = field(default_factory=dict)
    provider_fallback: Optional[str] = None
    constraints_applied: list[str] = field(default_factory=list)
    feasible: bool = True
    risk_separate_from_complexity: bool = True
    distinct_stronger_available: bool = True


# Cost estimates per component (in USD, labeled as estimates)
COST_ESTIMATES = {
    "calculator": 0.0,
    "mock-model": 0.0008,
    "mock-model-stronger": 0.01,
    "vector-retrieval": 0.0005,
    "verifier": 0.002,
    "multimodal-processor": 0.001,
    "hf-model-light": 0.001,
    "hf-model": 0.008,
    "gemini-model-light": 0.001,
    "gemini-model": 0.008,
}

# Latency estimates per component (ms)
LATENCY_ESTIMATES = {
    "calculator": 5,
    "mock-model": 120,
    "mock-model-stronger": 800,
    "vector-retrieval": 120,
    "verifier": 150,
    "multimodal-processor": 200,
    "hf-model-light": 350,
    "hf-model": 1100,
    "gemini-model-light": 350,
    "gemini-model": 1200,
}

# Quality thresholds per mode
QUALITY_THRESHOLDS = {
    "fast": 0.6,
    "balanced": 0.75,
    "high_assurance": 0.9,
}


class EnhancedAnalyzer:
    """Request analyzer with constrained cost/latency/tool route optimization."""

    def __init__(self) -> None:
        self._base = RequestAnalyzer()

    def _spec_map(self) -> dict[str, Any]:
        """Return live ComponentSpec map keyed by component_id from the runtime registry."""
        return {spec.component_id: spec for spec in adapter_registry.specs()}

    def _component_cost(self, component_id: str) -> float:
        if component_id == "calculator":
            return 0.0
        spec = adapter_registry.get_spec(component_id)
        if spec is not None and spec.estimated_cost_usd is not None:
            return float(spec.estimated_cost_usd)
        if component_id in COST_ESTIMATES:
            return float(COST_ESTIMATES[component_id])
        return 0.005 if "model" in str(component_id).lower() else 0.002

    def _component_latency(self, component_id: str) -> int:
        spec = adapter_registry.get_spec(component_id)
        if spec is not None and spec.estimated_latency_ms is not None:
            return int(spec.estimated_latency_ms)
        return int(LATENCY_ESTIMATES.get(component_id, 100))

    def _resolve_available_component(
        self,
        component_type: str,
        *,
        preferred: str,
        required_capability: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve an available registered component matching type/capability dynamically."""
        specs = self._spec_map()
        pref_spec = specs.get(preferred)
        if (
            pref_spec is not None
            and pref_spec.available
            and pref_spec.component_type == component_type
            and (not required_capability or required_capability in pref_spec.capabilities)
        ):
            return preferred

        # Otherwise scan all live specs matching type + capability + available
        candidates = [
            s
            for s in specs.values()
            if s.available
            and s.component_type == component_type
            and (not required_capability or required_capability in s.capabilities)
        ]
        if candidates:
            candidates.sort(key=lambda s: (float(s.estimated_cost_usd or 0.0), s.component_id))
            return candidates[0].component_id
        # Fallback if registry is empty (e.g. unit test invoking EnhancedAnalyzer in isolation)
        return preferred if not specs else None

    def analyze(
        self,
        query: str,
        mode: str = "balanced",
        files: list[dict[str, Any]] | None = None,
        max_cost_usd: Optional[float] = None,
        latency_target_ms: Optional[int] = None,
        allowed_tools: Optional[List[str]] = None,
        max_model_calls: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> RouteDecision:
        """Analyze request and produce a constrained routing decision with rationale."""
        files = files or []
        base = self._base.analyze(query=query, mode=mode, files=files)

        task_type = base["task_type"]
        complexity = base["complexity"]
        evidence_required = base.get("evidence_required", "low")
        risk = base["risk"]
        modalities = base["modalities"]
        freshness_needed = base["freshness_needed"]
        ambiguity = base["ambiguity"]
        clarification_needed = bool(base.get("clarification_needed", False))
        suggested_mode = base["suggested_mode"]
        required_capabilities = list(base.get("required_capabilities") or [])
        extracted_expr = base.get("extracted_expression")
        is_comparison = bool(base.get("is_comparison", False))
        target_entities = list(base.get("target_entities") or [])
        required_dimensions = list(base.get("required_dimensions") or [])
        deliverable_type = str(base.get("deliverable_type") or task_type)

        has_mm = "vision" in modalities or "audio" in modalities
        light_tier, strong_tier = self._select_model_tiers(require_media=has_mm)
        provider_fallback = self._detect_provider_fallback(light_tier, strong_tier)

        components, parts = self._select_components(
            task_type,
            complexity,
            risk,
            suggested_mode,
            modalities,
            clarification_needed,
            model_tiers=(light_tier, strong_tier),
            is_comparison=is_comparison,
            required_dimensions=required_dimensions,
        )

        # Apply constraints (allowed_tools, max_cost_usd, latency_target_ms, max_model_calls)
        components, constraints_applied, feasible = self._apply_constraints(
            components=components,
            parts=parts,
            risk=risk,
            max_cost_usd=max_cost_usd,
            latency_target_ms=latency_target_ms,
            allowed_tools=allowed_tools,
            max_model_calls=max_model_calls,
        )
        if provider_fallback and any(
            c in ("mock-model", "mock-model-stronger") for c in components
        ):
            constraints_applied.append(provider_fallback)

        if task_type == "current_facts" and not any(
            s.available and "live_web_search" in (s.capabilities or [])
            for s in self._spec_map().values()
        ):
            constraints_applied.append(
                "no live_web_search adapter registered; routing to persistent vector-retrieval"
            )

        estimated_cost = sum(self._component_cost(c) for c in components)
        estimated_latency = self._estimate_latency(components)
        quality_threshold = QUALITY_THRESHOLDS.get(suggested_mode, 0.75)
        distinct_stronger = self._models_are_distinct(light_tier, strong_tier)
        specs_by_id = self._spec_map()
        selected_specs = [
            {
                "component_id": c,
                "component_type": specs_by_id[c].component_type if c in specs_by_id else "unknown",
                "tier": specs_by_id[c].tier if c in specs_by_id else "unknown",
                "available": specs_by_id[c].available if c in specs_by_id else True,
                "capabilities": list(specs_by_id[c].capabilities) if c in specs_by_id else [],
                "estimated_cost_usd": self._component_cost(c),
                "estimated_latency_ms": self._component_latency(c),
            }
            for c in components
        ]
        budget_summary = {
            "max_cost_usd": max_cost_usd,
            "latency_target_ms": latency_target_ms,
            "max_model_calls": max_model_calls,
            "max_tokens": max_tokens,
            "estimated_cost_usd": round(estimated_cost, 6),
            "estimated_latency_ms": estimated_latency,
            "selected_specs": selected_specs,
        }

        rationale = self._build_rationale(
            task_type=task_type,
            complexity=complexity,
            risk=risk,
            mode=suggested_mode,
            components=components,
            cost=estimated_cost,
            latency=estimated_latency,
            modalities=modalities,
            freshness=freshness_needed,
            constraints_applied=constraints_applied,
            distinct_stronger_available=distinct_stronger,
        )

        return RouteDecision(
            task_type=task_type,
            complexity=complexity,
            evidence_required=evidence_required,
            risk=risk,
            modalities=modalities,
            freshness_needed=freshness_needed,
            ambiguity=ambiguity,
            clarification_needed=clarification_needed,
            suggested_mode=suggested_mode,
            components=components,
            estimated_cost_usd=round(estimated_cost, 6),
            estimated_latency_ms=estimated_latency,
            quality_threshold=quality_threshold,
            rationale=rationale,
            extracted_expression=extracted_expr,
            is_comparison=is_comparison,
            target_entities=target_entities,
            required_dimensions=required_dimensions,
            deliverable_type=deliverable_type,
            required_capabilities=required_capabilities,
            budget_summary=budget_summary,
            provider_fallback=provider_fallback,
            constraints_applied=constraints_applied,
            feasible=feasible,
            risk_separate_from_complexity=True,
            distinct_stronger_available=distinct_stronger,
        )

    @staticmethod
    def _models_are_distinct(light_comp: str, strong_comp: str) -> bool:
        """Check that light and stronger components actually map to distinct model IDs."""
        if light_comp == strong_comp:
            return False
        light_ad = adapter_registry.get(light_comp)
        strong_ad = adapter_registry.get(strong_comp)
        light_id = getattr(light_ad, "model", None) or getattr(adapter_registry.get_spec(light_comp), "model", None)
        strong_id = getattr(strong_ad, "model", None) or getattr(adapter_registry.get_spec(strong_comp), "model", None)
        if light_id and strong_id and str(light_id) == str(strong_id):
            return False
        return True

    def _detect_provider_fallback(self, light_tier: str, strong_tier: str) -> Optional[str]:
        """Return an explicit reason if configured live provider(s) fell back to mock tiers."""
        if light_tier not in ("mock-model", "mock-model-stronger") and strong_tier not in (
            "mock-model",
            "mock-model-stronger",
        ):
            return None
        from api.app.config import get_settings

        cfg = get_settings()
        if cfg.app_env != "production" and os.environ.get("PYTEST_CURRENT_TEST"):
            return None
        notes: list[str] = []
        if cfg.use_live_gemini:
            g_light = adapter_registry.get("gemini-model-light")
            g_strong = adapter_registry.get("gemini-model")
            if not ((g_light and g_light.health_check()) or (g_strong and g_strong.health_check())):
                notes.append(
                    "USE_LIVE_GEMINI=true but Gemini adapter unavailable; fell back to demo mock tier"
                )
        if cfg.use_live_hf:
            hf_light = adapter_registry.get("hf-model-light")
            hf_strong = adapter_registry.get("hf-model")
            if not ((hf_light and hf_light.health_check()) or (hf_strong and hf_strong.health_check())):
                notes.append(
                    "USE_LIVE_HF=true but Hugging Face adapter unavailable; fell back to demo mock tier"
                )
        return "; ".join(notes) if notes else None

    def _model_tiers(self) -> tuple[str, str]:
        """Return (light_component, strong_component) using active live provider tiers when enabled."""
        from api.app.config import get_settings

        cfg = get_settings()
        if cfg.app_env == "production" or not os.environ.get("PYTEST_CURRENT_TEST"):
            use_hf = cfg.use_live_hf
            use_gemini = cfg.use_live_gemini
            preferred = os.environ.get("LIVE_PROVIDER", "").lower().strip()

            order = (
                ("gemini", "huggingface")
                if preferred == "gemini" or (use_gemini and not use_hf)
                else ("huggingface", "gemini")
            )
            for prov in order:
                if prov == "gemini" and use_gemini:
                    g_light = adapter_registry.get("gemini-model-light")
                    g_strong = adapter_registry.get("gemini-model")
                    if (g_light and g_light.health_check()) or (g_strong and g_strong.health_check()):
                        return (
                            "gemini-model-light" if (g_light and g_light.health_check()) else "mock-model",
                            "gemini-model" if (g_strong and g_strong.health_check()) else "mock-model-stronger",
                        )
                if prov == "huggingface" and use_hf:
                    hf_light = adapter_registry.get("hf-model-light")
                    hf_strong = adapter_registry.get("hf-model")
                    if (hf_light and hf_light.health_check()) or (hf_strong and hf_strong.health_check()):
                        return (
                            "hf-model-light" if (hf_light and hf_light.health_check()) else "mock-model",
                            "hf-model" if (hf_strong and hf_strong.health_check()) else "mock-model-stronger",
                        )
        return "mock-model", "mock-model-stronger"

    def _select_model_tiers(self, *, require_media: bool = False) -> tuple[str, str]:
        """Prefer media-capable Gemini tiers for multimodal requests when configured."""
        if require_media and not os.environ.get("PYTEST_CURRENT_TEST"):
            from api.app.config import get_settings

            cfg = get_settings()
            if cfg.use_live_gemini:
                g_light = adapter_registry.get("gemini-model-light")
                g_strong = adapter_registry.get("gemini-model")
                if (g_light and g_light.health_check()) or (g_strong and g_strong.health_check()):
                    return (
                        "gemini-model-light" if (g_light and g_light.health_check()) else "mock-model",
                        "gemini-model" if (g_strong and g_strong.health_check()) else "mock-model-stronger",
                    )
        return self._model_tiers()

    def _select_components(
        self,
        task_type: str,
        complexity: str,
        risk: str,
        mode: str,
        modalities: list[str],
        clarification_needed: bool = False,
        model_tiers: Optional[tuple[str, str]] = None,
        is_comparison: bool = False,
        required_dimensions: Optional[list[str]] = None,
    ) -> tuple[list[str], list[str]]:
        """Select minimum sufficient components for the task."""
        has_multimodal = "vision" in modalities or "audio" in modalities
        light_model, strong_model = model_tiers or self._select_model_tiers(
            require_media=has_multimodal
        )
        components: list[str] = []
        parts: list[str] = []

        calc_comp = self._resolve_available_component(
            "calculator",
            preferred="calculator",
            required_capability="deterministic_arithmetic",
        )
        ret_comp = self._resolve_available_component(
            "retrieval",
            preferred="vector-retrieval",
        )
        mm_comp = self._resolve_available_component(
            "multimodal",
            preferred="multimodal-processor",
        )
        ver_comp = self._resolve_available_component(
            "verifier",
            preferred="verifier",
        )

        if clarification_needed:
            return [light_model], ["lightweight model to ask a clarifying question instead of guessing"]

        if task_type == "arithmetic" and calc_comp:
            components = [calc_comp]
            parts.append("deterministic calculator (no LLM needed for exact math)")
            return components, parts

        if has_multimodal and mm_comp:
            components.append(mm_comp)
            parts.append("multimodal pre-processing for image/audio context")

        if task_type == "technical_diagnosis":
            if ret_comp:
                components.extend([ret_comp, ret_comp])
                parts.append("parallel log + documentation vector retrieval")
            model_comp = (
                strong_model
                if mode == "high_assurance" or risk == "high"
                else light_model
            )
            components.append(model_comp)
            parts.append(f"{model_comp} model for root-cause synthesis")
            if mode != "fast" and ver_comp:
                components.append(ver_comp)
                parts.append("independent verifier for evidence-gated diagnosis")
        elif task_type == "document_qa":
            if ret_comp:
                components.append(ret_comp)
                parts.append("semantic vector retrieval for grounded passages")
            use_stronger = (
                mode == "high_assurance"
                or risk == "high"
                or (is_comparison and complexity == "high")
            )
            model_comp = strong_model if use_stronger else light_model
            components.append(model_comp)
            parts.append(f"{model_comp} model for cited synthesis")
            if ver_comp and (
                mode == "high_assurance"
                or risk == "high"
                or (is_comparison and len(required_dimensions or []) >= 2 and mode != "fast")
            ):
                components.append(ver_comp)
                parts.append("independent verifier for evidence grounding")
        elif task_type == "current_facts":
            if ret_comp:
                components.append(ret_comp)
                parts.append("semantic vector retrieval for source facts")
            model_comp = (
                strong_model
                if risk == "high" or mode == "high_assurance"
                else light_model
            )
            components.append(model_comp)
            parts.append(f"{model_comp} model for synthesis")
            if (risk == "high" or mode == "high_assurance") and ver_comp:
                components.append(ver_comp)
                parts.append("independent verifier for citation support")
        elif is_comparison and len(required_dimensions or []) >= 2 and mode != "fast":
            if ret_comp:
                components.append(ret_comp)
                parts.append("retrieval to ground requested comparison dimensions")
            use_stronger = mode == "high_assurance" or risk == "high" or complexity == "high"
            model_comp = strong_model if use_stronger else light_model
            components.append(model_comp)
            parts.append(f"{model_comp} model for structured comparison")
            if ver_comp:
                components.append(ver_comp)
                parts.append("independent verifier for coverage and entity grounding")
        else:
            use_stronger = (
                mode == "high_assurance" or risk == "high" or complexity == "high"
            )
            model_comp = strong_model if use_stronger else light_model
            components.append(model_comp)
            parts.append(f"{model_comp} model for general reasoning")
            if (risk == "high" or mode == "high_assurance") and ver_comp:
                components.append(ver_comp)
                parts.append("independent verifier for safety and consistency")

        return components, parts

    @staticmethod
    def _downgrade_tier(
        current: list[str], allowed_tools: Optional[List[str]]
    ) -> tuple[list[str], bool]:
        """Downgrade stronger LLM tier to its paired lightweight tier if permitted."""
        for strong_comp, light_comp in (
            ("mock-model-stronger", "mock-model"),
            ("hf-model", "hf-model-light"),
            ("gemini-model", "gemini-model-light"),
        ):
            if strong_comp in current and (not allowed_tools or light_comp in allowed_tools):
                return [light_comp if c == strong_comp else c for c in current], True
        return current, False

    def _apply_constraints(
        self,
        components: list[str],
        parts: list[str],
        risk: str,
        max_cost_usd: Optional[float],
        latency_target_ms: Optional[int],
        allowed_tools: Optional[List[str]],
        max_model_calls: Optional[int] = None,
    ) -> tuple[list[str], list[str], bool]:
        """Downgrade or restrict route to obey explicit budgets and tool allowlists."""
        applied: list[str] = []
        current = list(components)

        if allowed_tools:
            allowed_set = set(allowed_tools)
            filtered: list[str] = []
            for comp in current:
                if comp in allowed_set:
                    filtered.append(comp)
                elif comp == "mock-model-stronger" and "mock-model" in allowed_set:
                    filtered.append("mock-model")
                    applied.append("downgraded stronger model to lightweight per allowed_tools")
                elif comp == "hf-model" and "hf-model-light" in allowed_set:
                    filtered.append("hf-model-light")
                    applied.append("downgraded hf-model to hf-model-light per allowed_tools")
                elif comp == "gemini-model" and "gemini-model-light" in allowed_set:
                    filtered.append("gemini-model-light")
                    applied.append("downgraded gemini-model to gemini-model-light per allowed_tools")
                elif comp == "calculator":
                    fallback = next(
                        (
                            m
                            for m in (
                                "gemini-model-light",
                                "hf-model-light",
                                "mock-model",
                                "gemini-model",
                                "hf-model",
                                "mock-model-stronger",
                            )
                            if m in allowed_set
                        ),
                        None,
                    )
                    if fallback:
                        filtered.append(fallback)
                        applied.append(f"calculator excluded by allowed_tools; fell back to {fallback}")
                    else:
                        applied.append("required component calculator blocked by allowed_tools")
                elif comp in ("verifier", "multimodal-processor"):
                    applied.append(f"omitted optional {comp} per allowed_tools")
                else:
                    applied.append(f"required component {comp} blocked by allowed_tools")
            current = filtered

        # Check cost constraint
        if max_cost_usd is not None:
            est = sum(self._component_cost(c) for c in current)
            if est > max_cost_usd:
                current, downgraded = self._downgrade_tier(current, allowed_tools)
                if downgraded:
                    applied.append(
                        f"downgraded to lightweight model to fit ${max_cost_usd:.4f} max cost"
                    )
            est = sum(self._component_cost(c) for c in current)
            if est > max_cost_usd and "verifier" in current and risk != "high":
                current = [c for c in current if c != "verifier"]
                applied.append("skipped verifier node to fit cost budget")

        # Check latency constraint
        if latency_target_ms is not None and latency_target_ms > 0:
            est_lat = self._estimate_latency(current)
            if est_lat > latency_target_ms:
                current, downgraded = self._downgrade_tier(current, allowed_tools)
                if downgraded:
                    applied.append(
                        f"selected faster lightweight tier for {latency_target_ms}ms latency target"
                    )

        feasible = len(current) > 0
        if max_cost_usd is not None:
            final_cost = sum(self._component_cost(c) for c in current)
            if final_cost > max_cost_usd:
                applied.append(
                    f"estimated cost ${final_cost:.4f} exceeds max_cost_usd ${max_cost_usd:.4f}"
                )
                feasible = False

        if allowed_tools:
            allowed_set = set(allowed_tools)
            if any(c not in allowed_set for c in current):
                feasible = False

        if max_model_calls is not None:
            model_comps = {
                "mock-model",
                "mock-model-stronger",
                "hf-model",
                "hf-model-light",
                "gemini-model",
                "gemini-model-light",
            }
            planned_model_calls = sum(1 for c in current if c in model_comps)
            if planned_model_calls > max_model_calls:
                applied.append(
                    f"planned model calls ({planned_model_calls}) exceed max_model_calls ({max_model_calls})"
                )
                feasible = False
            elif max_model_calls == 1 and planned_model_calls == 1:
                applied.append("max_model_calls=1 restricts run to initial solver without LLM escalation")

        from api.app.config import get_settings

        cfg = get_settings()
        if cfg.app_env == "production" and not cfg.allow_mock_in_production:
            if any(c in ("mock-model", "mock-model-stronger") for c in current):
                applied.append(
                    "mock model fallback disabled in production without a configured live provider"
                )
                feasible = False

        return current, applied, feasible

    def _estimate_latency(self, components: list[str]) -> int:
        if not components:
            return 0
        # Multimodal + retrieval run concurrently when both present
        parallel_head = [c for c in components if c in ("multimodal-processor", "vector-retrieval")]
        sequential_tail = [c for c in components if c not in ("multimodal-processor", "vector-retrieval")]
        head_ms = max((self._component_latency(c) for c in parallel_head), default=0)
        tail_ms = sum(self._component_latency(c) for c in sequential_tail)
        return head_ms + tail_ms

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
        constraints_applied: list[str],
        distinct_stronger_available: bool = True,
    ) -> str:
        """Construct a concise, factual rationale grounded strictly in selected components."""
        if not components:
            detail = "; ".join(constraints_applied) if constraints_applied else "no eligible components matched constraints"
            return f"No route selected: {detail}."

        sentences: list[str] = []
        has_calc = "calculator" in components
        ret_count = sum(1 for c in components if c == "vector-retrieval")
        has_mm = "multimodal-processor" in components
        has_verifier = "verifier" in components
        has_stronger = any(
            c in ("mock-model-stronger", "hf-model", "gemini-model")
            for c in components
        )

        if components == ["calculator"] or has_calc:
            sentences.append(
                "Exact arithmetic detected; selected deterministic calculator to avoid an LLM call."
            )
        else:
            prefix = (
                f"Non-text attachment ({', '.join(m for m in modalities if m != 'text')}) detected; metadata extraction included. "
                if has_mm
                else ""
            )
            if task_type == "document_qa" and ret_count >= 1:
                sentences.append(
                    f"{prefix}Document question detected; retrieval selected to provide grounded context."
                )
            elif task_type == "technical_diagnosis" and ret_count >= 2:
                sentences.append(
                    f"{prefix}Technical diagnosis detected; parallel log and documentation retrieval selected for grounded synthesis."
                )
            elif task_type == "technical_diagnosis" and ret_count >= 1:
                sentences.append(
                    f"{prefix}Technical diagnosis detected; retrieval selected for diagnostic context."
                )
            elif task_type == "current_facts" and ret_count >= 1:
                sentences.append(
                    f"{prefix}Current-facts query detected; retrieval selected for dated context."
                )
            elif task_type in ("document_qa", "technical_diagnosis", "current_facts"):
                sentences.append(
                    f"{prefix}{task_type.replace('_', ' ').capitalize()} detected; routed directly to synthesis because retrieval was excluded."
                )
            elif has_stronger:
                sentences.append(
                    f"{prefix}{mode.replace('_', '-').capitalize()} request (complexity={complexity}, risk={risk}); stronger synthesis tier selected."
                )
            else:
                sentences.append(
                    f"{prefix}Lightweight route selected (complexity={complexity}, risk={risk}) to minimize cost and latency."
                )

        if has_verifier:
            if mode == "high_assurance":
                sentences.append(
                    "High-assurance request; selected verification before returning the result."
                )
            else:
                sentences.append(
                    f"Selected independent verification before returning the result ({risk} risk)."
                )

        if not distinct_stronger_available and any(
            c in components for c in ("gemini-model", "hf-model")
        ):
            sentences.append(
                "Note: configured stronger component shares underlying model ID with lightweight tier."
            )
        if constraints_applied:
            sentences.append(f"Constraints applied: {'; '.join(constraints_applied)}.")

        return " ".join(sentences)
