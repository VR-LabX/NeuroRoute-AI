"""Typed schemas for NeuroRoute: requests, plans, nodes, events, validation, receipts.

All models are Pydantic v2. Provider-neutral: no vendor-specific fields leak into
the shared contract.

Enum classes are used (rather than Literal) so code can reference members
attribute-style (e.g. ``EventType.RUN_CREATED``) while still serializing to the
plain string values on the wire.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class AgentRole(str, Enum):
    TRIAGE = "triage"
    PLANNER = "planner"
    RESEARCH = "research"
    SOLVER = "solver"
    VERIFIER = "verifier"
    MULTIMODAL = "multimodal"
    TOOL = "calculator"
    RECOVERY = "recovery"


def default_role_for_component_type(component_type: str) -> str:
    mapping = {
        "retrieval": AgentRole.RESEARCH.value,
        "model": AgentRole.SOLVER.value,
        "verifier": AgentRole.VERIFIER.value,
        "multimodal": AgentRole.MULTIMODAL.value,
        "calculator": AgentRole.TOOL.value,
    }
    return mapping.get(component_type, component_type)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _new_id() -> str:
    return uuid4().hex


# ---------------------------------------------------------------------------
# Enums (str enums coerce from plain strings on input, serialize to value)
# ---------------------------------------------------------------------------


class Mode(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    HIGH_ASSURANCE = "high_assurance"


class ComponentType(str, Enum):
    MODEL = "model"
    RETRIEVAL = "retrieval"
    CALCULATOR = "calculator"
    VERIFIER = "verifier"
    MULTIMODAL = "multimodal"


class NodeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    RETRYING = "retrying"
    CANCELLED = "cancelled"


class EventType(str, Enum):
    RUN_CREATED = "run.created"
    PLAN_CREATED = "plan.created"
    NODE_STARTED = "node.started"
    NODE_COMPLETED = "node.completed"
    NODE_FAILED = "node.failed"
    VALIDATION_COMPLETED = "validation.completed"
    ESCALATION_TRIGGERED = "escalation.triggered"
    RUN_COMPLETED = "run.completed"
    RUN_ABSTAINED = "run.abstained"
    RUN_CANCELLED = "run.cancelled"


class CostBasis(str, Enum):
    METERED = "metered"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


# ---------------------------------------------------------------------------
# Request / plan models
# ---------------------------------------------------------------------------


class RunRequest(BaseModel):
    model_config = ConfigDict(
        use_enum_values=True,
        json_schema_extra={"example": {"query": "What is 2 + 2 * 3?"}},
    )

    query: str = Field(..., min_length=1, max_length=4000)
    mode: Mode = Mode.BALANCED
    max_cost_usd: Optional[float] = Field(default=None, ge=0)
    latency_target_ms: Optional[int] = Field(default=None, ge=0)
    max_model_calls: Optional[int] = Field(default=None, ge=1, le=20)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    allowed_tools: Optional[List[str]] = None
    files: Optional[List[Dict[str, Any]]] = Field(default_factory=list)


class ResearchEvidenceContract(BaseModel):
    """Typed output contract produced by the Research node and consumed by Solver & Verifier."""

    passages: List[Dict[str, Any]] = Field(default_factory=list)
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    coverage: Literal["sufficient", "partial", "empty"] = "empty"
    live_web_search_executed: bool = False
    collection: Optional[str] = None


class RecoveryFeedback(BaseModel):
    """Structured diagnostic passed from Recovery Controller into a repair Solver node."""

    round: int = 1
    trigger: str
    failed_checks: List[str] = Field(default_factory=list)
    unresolved_uncertainty: List[str] = Field(default_factory=list)
    prior_node_ids: List[str] = Field(default_factory=list)


class Node(BaseModel):
    """A single node in the execution graph."""

    model_config = ConfigDict(use_enum_values=True)

    node_id: str = Field(default_factory=_new_id)
    component_type: ComponentType
    component: str  # registered component name, e.g. "calculator", "mock-model"
    agent_role: Optional[AgentRole] = None
    input: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(default_factory=list)
    timeout_ms: int = Field(default=10000, ge=1)
    max_retries: int = Field(default=2, ge=0)
    validators: List[str] = Field(default_factory=list)


class Plan(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    plan_id: str = Field(default_factory=_new_id)
    run_id: str
    nodes: List[Node] = Field(default_factory=list)
    dependencies: Dict[str, Any] = Field(default_factory=dict)
    max_depth: int = Field(default=5, ge=1, le=20)
    max_nodes: int = Field(default=10, ge=1, le=100)
    max_model_calls: int = Field(default=5, ge=1, le=20)
    timeout_ms: int = Field(default=30000, ge=1000)
    max_retries: int = Field(default=2, ge=0, le=10)
    route: List[str] = Field(default_factory=list)  # component names in order


# ---------------------------------------------------------------------------
# Result / event / receipt models
# ---------------------------------------------------------------------------


class NodeResult(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    node_id: str
    status: NodeStatus = NodeStatus.PENDING
    output: Optional[Any] = None
    error: Optional[str] = None
    duration_ms: Optional[int] = None
    provider: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    cost_basis: CostBasis = CostBasis.UNAVAILABLE
    cost_usd: Optional[float] = None


class Event(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    event_id: str = Field(default_factory=_new_id)
    run_id: str
    timestamp: str = Field(default_factory=_now_iso)
    node_id: Optional[str] = None
    event_type: EventType
    status: str
    payload: Optional[Dict[str, Any]] = None


class ValidationResult(BaseModel):
    node_id: str
    passed: bool
    checks: List[str] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    reason: Optional[str] = None


class Receipt(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    run_id: str
    route: List[str]
    executed_components: List[str] = Field(default_factory=list)
    models_used: List[str] = Field(default_factory=list)
    execution_mode: str = "demo_mock"
    elapsed_ms: int
    cost_usd: Optional[float] = None
    cost_basis: CostBasis = CostBasis.UNAVAILABLE
    model_calls: int = 0
    live_model_calls: int = 0
    simulated_model_calls: int = 0
    tool_executions: int = 0
    retry_count: int = 0
    validation_status: str
    verification_outcome: str = "unverified"
    stop_reason: str
    answer: Optional[str] = None
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    usage_summary: Dict[str, Any] = Field(default_factory=dict)
    budget_consumption: Dict[str, Any] = Field(default_factory=dict)
    escalation_history: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    node_results: Dict[str, NodeResult] = Field(default_factory=dict)


class Run(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    run_id: str
    status: str = "created"
    mode: Mode = Mode.BALANCED
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
    plan: Optional[Plan] = None
    results: Dict[str, NodeResult] = Field(default_factory=dict)
    receipt: Optional[Receipt] = None
    error: Optional[str] = None
