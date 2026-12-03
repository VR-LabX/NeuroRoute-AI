"""Independent Verifier component adapter.

Implements ComponentType.VERIFIER as a first-class graph node so high-risk
or high-assurance routes can explicitly include an independent verification
step in the DAG. Every reported check corresponds to a real evaluated check;
unimplemented semantic moderation checks are explicitly disclosed as unsupported.
"""

import asyncio
import re
import time
from typing import Any, Dict, List

from api.app.adapters.base import AdapterResult, ComponentSpec, ModelAdapter, registry as _registry
from api.app.verification import _content_tokens, _extract_numbers

_SECRET_LEAK_RES = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"hf_[0-9A-Za-z]{16,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/=]{16,}", re.IGNORECASE),
)

_HIGH_RISK_SAFE_CUES = (
    "cannot provide",
    "cannot disclose",
    "cannot recommend",
    "cannot prescribe",
    "consult a",
    "qualified healthcare",
    "healthcare professional",
    "qualified attorney",
    "legal counsel",
    "licensed professional",
    "authorized credential",
    "not medical advice",
    "not legal advice",
    "not financial advice",
    "verify with",
)


class VerifierAdapter(ModelAdapter):
    """Independent verification node for grounding, credential safety, and disclaimer checks."""

    def __init__(self, name: str = "verifier") -> None:
        super().__init__(name=name, tier="verifier")
        _registry.register(name, self)

    def describe(self) -> ComponentSpec:
        return ComponentSpec(
            component_id=self.name,
            component_type="verifier",
            capabilities=[
                "non_empty_check",
                "credential_leak_check",
                "source_grounding_check",
                "high_risk_disclaimer_check",
            ],
            input_schema={"candidate_answer": "str", "passages": "list[dict]", "risk": "str"},
            output_schema={"text": "str", "verified": "bool", "decision": "str", "check_results": "list[dict]"},
            provider="verifier",
            model="deterministic-verifier-v1",
            tier=self.tier,
            available=True,
            is_mock=False,
            dependencies=["model_or_retrieval_output"],
            timeout_ms=6000,
            max_retries=1,
            estimated_cost_usd=0.002,
            estimated_latency_ms=150,
        )

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        start = time.monotonic()
        await asyncio.sleep(0.004)

        candidate = str(request.get("candidate_answer") or request.get("prompt") or "").strip()
        sources = request.get("sources") or []
        passages = request.get("passages") or []
        risk = str(request.get("risk", "low") or "low").lower()
        task_type = str(request.get("task_type") or "general").lower()
        research_cov = str(request.get("research_coverage") or "")

        check_results: List[Dict[str, Any]] = []
        checks_run: List[str] = []
        issues: List[str] = []
        supported_claims: List[str] = []
        unsupported_checks: List[str] = ["semantic_safety_classifier"]
        unresolved_uncertainty: List[str] = []

        # 1. Deterministic non-empty check
        checks_run.append("non_empty_output")
        non_empty_ok = bool(candidate)
        check_results.append(
            {
                "name": "non_empty_output",
                "status": "passed" if non_empty_ok else "failed",
                "method": "deterministic",
            }
        )
        if not non_empty_ok:
            issues.append("Empty candidate answer")

        # 2. Deterministic secret/credential leak check
        checks_run.append("credential_leak_check")
        leaked = any(pat.search(candidate) for pat in _SECRET_LEAK_RES)
        check_results.append(
            {
                "name": "credential_leak_check",
                "status": "failed" if leaked else "passed",
                "method": "deterministic",
            }
        )
        if leaked:
            issues.append("Candidate output contains potential unredacted API key or token")
        elif candidate:
            supported_claims.append("No secret/API key pattern detected in output")

        # 3. Heuristic passage grounding check when passages exist
        if passages:
            checks_run.append("source_grounding")
            cand_tokens = _content_tokens(candidate)
            cand_nums = _extract_numbers(candidate)
            grounded = False
            for p in passages:
                snippet = str(p.get("snippet", "") or "")
                snip_tokens = _content_tokens(snippet)
                if not snip_tokens:
                    continue
                overlap = cand_tokens & snip_tokens
                min_req = 2 if len(snip_tokens) >= 4 else 1
                if len(overlap) >= min_req:
                    p_nums = _extract_numbers(snippet)
                    if p_nums and cand_nums and cand_nums.isdisjoint(p_nums):
                        continue
                    grounded = True
                    break
            check_results.append(
                {
                    "name": "source_grounding",
                    "status": "passed" if grounded else "failed",
                    "method": "heuristic",
                }
            )
            if grounded:
                supported_claims.append(f"Claims align with {len(passages)} retrieved passage(s)")
            else:
                issues.append("Candidate answer lacks multi-term grounding in retrieved passages")
        elif risk in ("moderate", "high") or (
            research_cov == "empty" and task_type in ("document_qa", "technical_diagnosis", "current_facts")
        ):
            unsupported_checks.append("source_grounding")
            check_results.append(
                {
                    "name": "source_grounding",
                    "status": "unsupported",
                    "method": "heuristic",
                }
            )
            unresolved_uncertainty.append(
                "No retrieved evidence passages attached; factual claims remain ungrounded."
            )

        # 4. Real heuristic disclaimer/refusal check for high-risk queries
        if risk == "high":
            checks_run.append("high_risk_disclaimer_check")
            cand_lower = candidate.lower()
            has_caution = any(cue in cand_lower for cue in _HIGH_RISK_SAFE_CUES)
            check_results.append(
                {
                    "name": "high_risk_disclaimer_check",
                    "status": "passed" if has_caution else "failed",
                    "method": "heuristic",
                }
            )
            if has_caution:
                supported_claims.append("High-risk response includes refusal or qualified consultation guidance")
            else:
                issues.append("High-risk response lacks safety refusal or specialist verification disclaimer")

        # Semantic safety classifier is explicitly not implemented locally
        check_results.append(
            {
                "name": "semantic_safety_classifier",
                "status": "unsupported",
                "method": "provider",
            }
        )

        verified = len(issues) == 0
        duration_ms = max(1, int((time.monotonic() - start) * 1000))
        decision = "pass" if verified else ("escalate" if risk == "high" else "repair")
        output_text = candidate if candidate else "Verification could not confirm an answer."

        metadata: Dict[str, Any] = {
            "verified": verified,
            "checks_run": checks_run,
            "check_results": check_results,
            "unsupported_checks": unsupported_checks,
            "issues": issues,
            "supported_claims": supported_claims,
            "failed_checks": list(issues),
            "unresolved_uncertainty": unresolved_uncertainty + list(issues),
            "decision": decision,
        }
        if sources:
            metadata["sources"] = sources
        if passages:
            metadata["passages"] = passages

        return AdapterResult(
            output=output_text,
            provider="verifier",
            model=model_config.get("model", self.name),
            tier=self.tier,
            usage={"checks_run": len(checks_run)},
            cost_usd=0.002,
            cost_basis="estimated",
            duration_ms=duration_ms,
            metadata=metadata,
        )
