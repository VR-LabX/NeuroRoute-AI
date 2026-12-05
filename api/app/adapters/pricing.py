"""Documented model pricing catalog and provider-token cost calculation.

Separates three distinct accounting concepts:
1. Provider-reported token usage (`usage_basis="provider_reported"` from API metadata)
2. Calculated USD cost estimates (`cost_basis="estimated"`, calculated from
   provider-reported tokens * documented catalog rates or explicit env overrides)
3. Actual billed cost (`actual_billed_cost_usd=None`, `actual_billing_verified=False`
   unless reconciled directly against provider billing invoices).

Unknown models or un-metered responses retain ``cost_usd=None`` (``unavailable``)
rather than inventing synthetic rates.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple


@dataclass(frozen=True)
class ModelPricingSpec:
    """Published standard paid-tier rates (USD per 1M tokens) for an exact model ID."""

    model_id: str
    provider: str
    input_per_1m_usd: float
    output_per_1m_usd: float  # includes reasoning/thinking tokens where applicable
    cached_input_per_1m_usd: float
    audio_input_per_1m_usd: Optional[float] = None
    source: str = ""


# Exact documented rates from Google AI Developer API pricing docs
# (https://ai.google.dev/gemini-api/docs/pricing, Standard Paid Tier, USD / 1M tokens).
DOCUMENTED_MODEL_PRICING: Dict[str, ModelPricingSpec] = {
    "gemini-3.5-flash-lite": ModelPricingSpec(
        model_id="gemini-3.5-flash-lite",
        provider="gemini",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        cached_input_per_1m_usd=0.03,
        audio_input_per_1m_usd=0.30,
        source="ai.google.dev/gemini-api/docs/pricing (gemini-3.5-flash-lite standard paid tier)",
    ),
    "gemini-3.1-flash-lite": ModelPricingSpec(
        model_id="gemini-3.1-flash-lite",
        provider="gemini",
        input_per_1m_usd=0.25,
        output_per_1m_usd=1.50,
        cached_input_per_1m_usd=0.025,
        audio_input_per_1m_usd=0.50,
        source="ai.google.dev/gemini-api/docs/pricing (gemini-3.1-flash-lite standard paid tier)",
    ),
    "gemini-2.5-flash-lite": ModelPricingSpec(
        model_id="gemini-2.5-flash-lite",
        provider="gemini",
        input_per_1m_usd=0.10,
        output_per_1m_usd=0.40,
        cached_input_per_1m_usd=0.01,
        audio_input_per_1m_usd=0.30,
        source="ai.google.dev/gemini-api/docs/pricing (gemini-2.5-flash-lite standard paid tier)",
    ),
    "gemini-2.5-flash": ModelPricingSpec(
        model_id="gemini-2.5-flash",
        provider="gemini",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
        cached_input_per_1m_usd=0.03,
        audio_input_per_1m_usd=1.00,
        source="ai.google.dev/gemini-api/docs/pricing (gemini-2.5-flash standard paid tier)",
    ),
}


def _read_float_env(keys: Tuple[str, ...]) -> Optional[float]:
    for key in keys:
        raw = os.environ.get(key)
        if raw is None or not str(raw).strip():
            continue
        try:
            val = float(raw)
            if val >= 0:
                return val
        except ValueError:
            continue
    return None


def resolve_env_token_pricing(provider: str, tier: str) -> Optional[Dict[str, Any]]:
    """Read optional USD/1M token overrides from backend environment variables."""
    prov_prefix = "GEMINI" if provider == "gemini" else ("HF" if provider == "huggingface" else provider.upper())
    tier_tag = "LIGHTWEIGHT" if tier == "lightweight" else "STRONGER"

    in_rate = _read_float_env(
        (f"{prov_prefix}_{tier_tag}_INPUT_COST_PER_1M_TOKENS", f"{prov_prefix}_INPUT_COST_PER_1M_TOKENS")
    )
    out_rate = _read_float_env(
        (f"{prov_prefix}_{tier_tag}_OUTPUT_COST_PER_1M_TOKENS", f"{prov_prefix}_OUTPUT_COST_PER_1M_TOKENS")
    )
    cached_rate = _read_float_env(
        (f"{prov_prefix}_{tier_tag}_CACHED_COST_PER_1M_TOKENS", f"{prov_prefix}_CACHED_COST_PER_1M_TOKENS")
    )
    blended_rate = _read_float_env(
        (f"{prov_prefix}_{tier_tag}_COST_PER_1M_TOKENS", f"{prov_prefix}_COST_PER_1M_TOKENS")
    )

    if in_rate is not None or out_rate is not None or cached_rate is not None:
        resolved_in = in_rate if in_rate is not None else blended_rate
        resolved_out = out_rate if out_rate is not None else blended_rate
        if resolved_in is not None and resolved_out is not None:
            return {
                "kind": "split_env",
                "input_per_1m": resolved_in,
                "output_per_1m": resolved_out,
                "cached_input_per_1m": cached_rate if cached_rate is not None else resolved_in,
                "audio_input_per_1m": resolved_in,
                "source": f"configured env split rate ({prov_prefix}_{tier_tag})",
            }

    if blended_rate is not None:
        return {
            "kind": "blended_env",
            "blended_per_1m": blended_rate,
            "source": f"configured env rate ({prov_prefix}_{tier_tag}_COST_PER_1M_TOKENS / {prov_prefix}_COST_PER_1M_TOKENS)",
        }

    return None


def lookup_documented_pricing(*candidate_model_ids: Optional[str]) -> Optional[ModelPricingSpec]:
    """Return documented catalog pricing only for an exact recognized model ID."""
    for raw_id in candidate_model_ids:
        if not raw_id:
            continue
        norm = str(raw_id).strip()
        if norm in DOCUMENTED_MODEL_PRICING:
            return DOCUMENTED_MODEL_PRICING[norm]
    return None


def compute_live_call_cost(
    *,
    provider: str,
    tier: str,
    requested_model: Optional[str],
    reported_model: Optional[str],
    usage_metered: bool,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    audio_input_tokens: int = 0,
    has_audio_media: bool = False,
) -> Dict[str, Any]:
    """Compute a transparent calculated USD estimate or retain unavailable (None)."""
    if not usage_metered:
        return {
            "cost_usd": None,
            "cost_basis": "unavailable",
            "pricing_source": "unavailable",
            "pricing_reference": None,
            "cost_calculation_method": "unavailable_missing_provider_usage",
            "actual_billed_cost_usd": None,
            "actual_billing_verified": False,
            "cost_breakdown": None,
        }

    pt = max(0, int(prompt_tokens or 0))
    ct = max(0, int(completion_tokens or 0))
    rt = max(0, int(reasoning_tokens or 0))
    cached = min(pt, max(0, int(cached_tokens or 0)))
    non_cached_prompt = max(0, pt - cached)
    audio_in = min(non_cached_prompt, max(0, int(audio_input_tokens or 0)))
    std_in = max(0, non_cached_prompt - audio_in)
    out_total = ct + rt

    env_pricing = resolve_env_token_pricing(provider, tier)
    if env_pricing is not None:
        if env_pricing["kind"] == "blended_env":
            rate = float(env_pricing["blended_per_1m"])
            total_toks = pt + out_total
            cost = round((total_toks / 1_000_000.0) * rate, 8)
            return {
                "cost_usd": cost,
                "cost_basis": "estimated",
                "pricing_source": "configured_env_rate",
                "pricing_reference": env_pricing["source"],
                "cost_calculation_method": "provider_reported_tokens_x_env_rate",
                "actual_billed_cost_usd": None,
                "actual_billing_verified": False,
                "cost_breakdown": {
                    "pricing_kind": "blended_env",
                    "rate_per_1m_usd": rate,
                    "prompt_tokens": pt,
                    "cached_tokens": cached,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "total_billed_tokens": total_toks,
                },
            }

        in_r = float(env_pricing["input_per_1m"])
        out_r = float(env_pricing["output_per_1m"])
        cached_r = float(env_pricing["cached_input_per_1m"])
        cost = round(
            (non_cached_prompt * in_r + cached * cached_r + out_total * out_r) / 1_000_000.0,
            8,
        )
        return {
            "cost_usd": cost,
            "cost_basis": "estimated",
            "pricing_source": "configured_env_rate",
            "pricing_reference": env_pricing["source"],
            "cost_calculation_method": "provider_reported_tokens_x_env_rate",
            "actual_billed_cost_usd": None,
            "actual_billing_verified": False,
            "cost_breakdown": {
                "pricing_kind": "split_env",
                "input_per_1m_usd": in_r,
                "cached_input_per_1m_usd": cached_r,
                "output_per_1m_usd": out_r,
                "uncached_input_tokens": non_cached_prompt,
                "cached_tokens": cached,
                "output_tokens": out_total,
            },
        }

    catalog_spec = lookup_documented_pricing(reported_model, requested_model)
    if catalog_spec is not None:
        in_r = catalog_spec.input_per_1m_usd
        audio_r = (
            catalog_spec.audio_input_per_1m_usd
            if catalog_spec.audio_input_per_1m_usd is not None
            else in_r
        )
        cached_r = catalog_spec.cached_input_per_1m_usd
        out_r = catalog_spec.output_per_1m_usd
        # If audio media was attached without per-modality token breakdown, apply audio rate to uncached input conservatively
        effective_audio_tokens = audio_in if audio_in > 0 else (non_cached_prompt if has_audio_media else 0)
        effective_std_tokens = max(0, non_cached_prompt - effective_audio_tokens)
        cost = round(
            (
                effective_std_tokens * in_r
                + effective_audio_tokens * audio_r
                + cached * cached_r
                + out_total * out_r
            )
            / 1_000_000.0,
            8,
        )
        return {
            "cost_usd": cost,
            "cost_basis": "estimated",
            "pricing_source": "documented_catalog_rate",
            "pricing_reference": catalog_spec.source,
            "cost_calculation_method": "provider_reported_tokens_x_documented_rate",
            "actual_billed_cost_usd": None,
            "actual_billing_verified": False,
            "cost_breakdown": {
                "pricing_kind": "documented_catalog",
                "matched_model_id": catalog_spec.model_id,
                "input_per_1m_usd": in_r,
                "audio_input_per_1m_usd": audio_r,
                "cached_input_per_1m_usd": cached_r,
                "output_per_1m_usd": out_r,
                "uncached_input_tokens": effective_std_tokens,
                "audio_input_tokens": effective_audio_tokens,
                "cached_tokens": cached,
                "completion_tokens": ct,
                "reasoning_tokens": rt,
            },
        }

    return {
        "cost_usd": None,
        "cost_basis": "unavailable",
        "pricing_source": "unavailable",
        "pricing_reference": None,
        "cost_calculation_method": "unavailable_missing_provider_rate",
        "actual_billed_cost_usd": None,
        "actual_billing_verified": False,
        "cost_breakdown": None,
    }
