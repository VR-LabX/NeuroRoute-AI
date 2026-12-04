"""Request Planner / Graph Generation (Stage 3 of the pipeline).

Uses the Input Gateway and Enhanced Request Analyzer to classify requests,
then builds a bounded execution DAG from registered, allowlisted components.
The plan is validated by the GraphValidator before it can be executed.

All routing rules are deterministic — no LLM controls permissions or budgets.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from packages.shared_schemas.schemas import (
    AgentRole,
    Node,
    Plan,
    RunRequest,
)
from api.app.gateway import extract_media_payloads, store_run_media, validate_and_process_files
from api.app.router_enhanced import EnhancedAnalyzer, RouteDecision
from api.app.validator import GraphValidator, ValidationError

# Hard bounds enforced outside the LLM
DEFAULT_MAX_DEPTH = 5
DEFAULT_MAX_NODES = 10
DEFAULT_TIMEOUT_MS = 30000
DEFAULT_MAX_RETRIES = 2

_enhanced_analyzer = EnhancedAnalyzer()
_validator = GraphValidator()


def plan_run(
    request: RunRequest,
    run_id: str,
    files: Optional[List[Dict[str, Any]]] = None,
    bypass_active_policy: bool = False,
) -> Plan:
    """Build a validated bounded DAG Plan from a RunRequest."""
    raw_files = files if files is not None else (request.files or [])
    sanitized_files, extracted_docs = validate_and_process_files(raw_files)
    media_payloads = extract_media_payloads(raw_files)
    store_run_media(run_id, media_payloads)

    effective_mode = request.mode
    active_policy_id = "v1_incumbent"
    if not bypass_active_policy:
        from api.app.optimizer import resolve_active_policy_mode

        effective_mode, active_policy_id = resolve_active_policy_mode(
            request.query,
            request.mode,
            sanitized_files,
            _enhanced_analyzer,
        )

    analysis: RouteDecision = _enhanced_analyzer.analyze(
        request.query,
        effective_mode,
        sanitized_files,
        max_cost_usd=request.max_cost_usd,
        latency_target_ms=request.latency_target_ms,
        allowed_tools=request.allowed_tools,
        max_model_calls=request.max_model_calls,
        max_tokens=request.max_tokens,
    )

    if not analysis.feasible:
        raise ValidationError(
            "No feasible route satisfies constraints: "
            + ("; ".join(analysis.constraints_applied) or "budget/tool limits")
        )

    mode = analysis.suggested_mode
    task_type = analysis.task_type
    complexity = analysis.complexity
    risk = analysis.risk
    modalities = analysis.modalities
    components = analysis.components

    nodes: List[Node] = []
    route: List[str] = list(components)
    node_reasons: Dict[str, str] = {}

    if components == ["calculator"]:
        expr = analysis.extracted_expression or request.query
        calc_node = Node(
            component_type="calculator",
            component="calculator",
            agent_role=AgentRole.TOOL,
            input={"expression": expr, "original_query": request.query},
            depends_on=[],
            timeout_ms=5000,
            max_retries=2,
            validators=["arithmetic_schema"],
        )
        nodes.append(calc_node)
        node_reasons[calc_node.node_id] = (
            "Exact arithmetic expression detected; deterministic AST calculator avoids LLM latency and hallucination."
        )
    else:
        parallel_deps: List[str] = []

        if "multimodal-processor" in components:
            mm_node = Node(
                component_type="multimodal",
                component="multimodal-processor",
                agent_role=AgentRole.MULTIMODAL,
                input={
                    "query": request.query,
                    "files": sanitized_files,
                    "modalities": modalities,
                },
                depends_on=[],
                timeout_ms=6000,
                max_retries=1,
                validators=["multimodal_check"],
            )
            nodes.append(mm_node)
            parallel_deps.append(mm_node.node_id)
            node_reasons[mm_node.node_id] = (
                f"Detected non-text modality ({', '.join(modalities)}); extracting visual/audio context first."
            )

        retrieval_count = components.count("vector-retrieval")
        if task_type == "technical_diagnosis" and retrieval_count >= 2:
            logs_node = Node(
                component_type="retrieval",
                component="vector-retrieval",
                agent_role=AgentRole.RESEARCH,
                input={
                    "query": request.query,
                    "collection": "logs",
                    "label": "Retrieve application logs",
                    "uploaded_docs": extracted_docs,
                },
                depends_on=[],
                timeout_ms=8000,
                max_retries=1,
                validators=["source_provenance"],
            )
            docs_node = Node(
                component_type="retrieval",
                component="vector-retrieval",
                agent_role=AgentRole.RESEARCH,
                input={
                    "query": request.query,
                    "collection": "docs",
                    "label": "Search technical docs",
                    "uploaded_docs": extracted_docs,
                },
                depends_on=[],
                timeout_ms=8000,
                max_retries=1,
                validators=["source_provenance"],
            )
            nodes.extend([logs_node, docs_node])
            parallel_deps.extend([logs_node.node_id, docs_node.node_id])
            node_reasons[logs_node.node_id] = (
                "Technical diagnosis requires production error logs; running in parallel with documentation search."
            )
            node_reasons[docs_node.node_id] = (
                "Searching engineering runbooks concurrently to correlate error signatures with documented fixes."
            )
        elif retrieval_count >= 1:
            ret_node = Node(
                component_type="retrieval",
                component="vector-retrieval",
                agent_role=AgentRole.RESEARCH,
                input={
                    "query": request.query,
                    "uploaded_docs": extracted_docs,
                    "target_entities": analysis.target_entities,
                    "required_dimensions": analysis.required_dimensions,
                    "freshness_needed": analysis.freshness_needed,
                },
                depends_on=[],
                timeout_ms=8000,
                max_retries=1,
                validators=["source_provenance"],
            )
            nodes.append(ret_node)
            parallel_deps.append(ret_node.node_id)
            node_reasons[ret_node.node_id] = (
                "Task requires source provenance (document Q&A or freshness); retrieving top relevant passages."
            )

        model_comps = [
            c
            for c in components
            if c
            in (
                "mock-model",
                "mock-model-stronger",
                "hf-model",
                "hf-model-light",
                "gemini-model",
                "gemini-model-light",
            )
        ]
        last_model_id: Optional[str] = None
        for model_comp in model_comps:
            m_node = Node(
                component_type="model",
                component=model_comp,
                agent_role=AgentRole.SOLVER,
                input={
                    "prompt": request.query,
                    "sources": [],
                    "task_type": task_type,
                    "evidence_required": analysis.evidence_required,
                    "clarification_needed": analysis.clarification_needed,
                    "target_entities": analysis.target_entities,
                    "required_dimensions": analysis.required_dimensions,
                    "is_comparison": analysis.is_comparison,
                },
                depends_on=list(parallel_deps),
                timeout_ms=(
                    15000
                    if model_comp in ("gemini-model", "gemini-model-light", "hf-model", "hf-model-light")
                    else 10000
                ),
                max_retries=1 if len(parallel_deps) > 0 else 2,
                validators=["schema_check"],
            )
            nodes.append(m_node)
            last_model_id = m_node.node_id
            if analysis.clarification_needed:
                node_reasons[m_node.node_id] = (
                    "Input ambiguity is high; lightweight model requests clarification instead of guessing."
                )
            elif model_comp in ("mock-model-stronger", "hf-model", "gemini-model"):
                node_reasons[m_node.node_id] = (
                    f"Stronger tier ({model_comp}) selected for {mode} assurance (complexity={complexity}, risk={risk})."
                )
            else:
                node_reasons[m_node.node_id] = (
                    f"Lightweight tier ({model_comp}) sufficient for complexity={complexity}, risk={risk}, minimizing cost and latency."
                )

        if "verifier" in components:
            v_deps = [last_model_id] if last_model_id else list(parallel_deps)
            v_node = Node(
                component_type="verifier",
                component="verifier",
                agent_role=AgentRole.VERIFIER,
                input={
                    "prompt": request.query,
                    "risk": risk,
                    "task_type": task_type,
                    "evidence_required": analysis.evidence_required,
                    "target_entities": analysis.target_entities,
                    "required_dimensions": analysis.required_dimensions,
                    "is_comparison": analysis.is_comparison,
                    "freshness_needed": analysis.freshness_needed,
                    "sources": [],
                },
                depends_on=v_deps,
                timeout_ms=6000,
                max_retries=1,
                validators=["verification_check"],
            )
            nodes.append(v_node)
            node_reasons[v_node.node_id] = (
                f"Evidence-gated independent verification required (evidence={analysis.evidence_required}, risk={risk})."
            )

    mode_timeouts = {"fast": 10000, "balanced": 20000, "high_assurance": 30000}
    mode_retries = {"fast": 1, "balanced": 2, "high_assurance": 2}
    effective_timeout = mode_timeouts.get(mode, DEFAULT_TIMEOUT_MS)
    if request.latency_target_ms is not None and request.latency_target_ms >= 1000:
        effective_timeout = min(effective_timeout, request.latency_target_ms)

    plan = Plan(
        run_id=run_id,
        nodes=nodes,
        max_depth=DEFAULT_MAX_DEPTH,
        max_nodes=DEFAULT_MAX_NODES,
        max_model_calls=request.max_model_calls or 5,
        timeout_ms=effective_timeout,
        max_retries=mode_retries.get(mode, DEFAULT_MAX_RETRIES),
        route=route,
    )

    _validator.validate(
        plan,
        allowed_tools=request.allowed_tools,
        max_cost_usd=request.max_cost_usd,
    )

    plan.dependencies = {
        "analysis": {
            "task_type": analysis.task_type,
            "complexity": analysis.complexity,
            "evidence_required": analysis.evidence_required,
            "risk": analysis.risk,
            "modalities": analysis.modalities,
            "freshness_needed": analysis.freshness_needed,
            "ambiguity": analysis.ambiguity,
            "clarification_needed": analysis.clarification_needed,
            "is_comparison": analysis.is_comparison,
            "target_entities": analysis.target_entities,
            "required_dimensions": analysis.required_dimensions,
            "deliverable_type": analysis.deliverable_type,
            "suggested_mode": analysis.suggested_mode,
            "required_capabilities": analysis.required_capabilities,
            "budget_summary": analysis.budget_summary,
            "provider_fallback": analysis.provider_fallback,
            "active_policy_id": active_policy_id,
            "components": analysis.components,
            "estimated_cost_usd": analysis.estimated_cost_usd,
            "estimated_latency_ms": analysis.estimated_latency_ms,
            "quality_threshold": analysis.quality_threshold,
            "rationale": analysis.rationale,
            "constraints_applied": analysis.constraints_applied,
            "risk_separate_from_complexity": analysis.risk_separate_from_complexity,
            "distinct_stronger_available": analysis.distinct_stronger_available,
        },
        "planned_route": list(route),
        "active_policy_id": active_policy_id,
        "node_reasons": node_reasons,
        "task_type": task_type,
        "complexity": complexity,
        "evidence_required": analysis.evidence_required,
        "risk": risk,
        "modalities": modalities,
        "mode": mode,
        "query": request.query,
        "max_cost_usd": request.max_cost_usd,
        "max_model_calls": request.max_model_calls,
        "max_tokens": request.max_tokens,
        "latency_target_ms": request.latency_target_ms,
        "allowed_tools": request.allowed_tools,
        "uploaded_docs": extracted_docs,
    }

    return plan
