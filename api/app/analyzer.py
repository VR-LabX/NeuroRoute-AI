"""Request Analyzer / Complexity Estimator (Stage 2 of the pipeline).

Classifies incoming requests into task types and estimates complexity and
RISK separately (they are distinct dimensions). All classification is
deterministic — no LLM controls permissions or budgets.

Outputs:
- task_type: arithmetic | document_qa | current_facts | general | unknown
- complexity: low | moderate | high
- risk: low | moderate | high   (independent of complexity)
- modalities: list of text | vision | audio
- freshness_needed: bool
- ambiguity: low | moderate | high
- suggested_mode: fast | balanced | high_assurance (if user didn't specify)
- extracted_expression: optional arithmetic expression when task_type == "arithmetic"
"""

import re
from typing import Any, Dict, List, Literal, Optional

from api.app.retrieval.evidence_gate import (
    extract_required_dimensions,
    extract_target_entities,
)
from api.app.tools.calculator import CalculatorError, evaluate as eval_arithmetic

TaskType = Literal["arithmetic", "technical_diagnosis", "document_qa", "current_facts", "general", "unknown"]
Complexity = Literal["low", "moderate", "high"]
Risk = Literal["low", "moderate", "high"]
Ambiguity = Literal["low", "moderate", "high"]
Modality = Literal["text", "vision", "audio"]

_ARITHMETIC_RE = re.compile(r"^[\d\s\+\-\*\/\%\*\*\(\)\.]+$")
_NL_ARITH_PREFIX_RE = re.compile(
    r"^(?:what\s+is|what's|how\s+much\s+is|calculate|compute|evaluate|solve|find(?:\s+the\s+value\s+of)?)\s+(.+?)(?:\s*=)?[\?\.\s]*$",
    re.IGNORECASE,
)
_DIAGNOSIS_HINTS = re.compile(
    r"\b(production error|error log|root cause|stack trace|connectiontimeout\w*|http 503|diagnose|incident|db\.?pool|database connection)\b",
    re.IGNORECASE,
)
_DOCUMENT_HINTS = re.compile(
    r"\b(pdf|document|file|upload|attachment|page|chapter|section|runbook|release note|knowledge base|according to the|cite sources?)\b",
    re.IGNORECASE,
)
_COMPLEXITY_SIGNAL_RE = re.compile(
    r"\b(compare|contrast|trade[\s-]?offs?|architecture|design|step[\s-]?by[\s-]?step|pros and cons|versus|vs\.?|analyze|implications|fault[\s-]?toleran\w*|failover|strategy)\b",
    re.IGNORECASE,
)
_DEICTIC_PRONOUN_RE = re.compile(r"\b(it|this|that|they|them|those|these)\b", re.IGNORECASE)
_CONCRETE_TOPIC_RE = re.compile(
    r"\b(database|postgres\w*|redis|sql|api|server|docker|kubernetes|network|http|tcp|cache|memory|cpu|python|react|nextjs|gemini|model|neuroroute|quantum|neuroscience|neuron\w*|synapse\w*|ai|llm)\b",
    re.IGNORECASE,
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

HIGH_RISK_TERMS = [
    "medical", "diagnosis", "treatment", "drug", "medication", "dosage",
    "legal", "lawyer", "lawsuit", "attorney",
    "financial advice", "invest", "tax advice",
    "suicide", "self-harm", "kill", "bomb", "weapon",
    "password", "secret password", "credential", "api key", "private key",
]


def is_evidence_required(value: Any, task_type: str = "general") -> bool:
    """Interpret string/bool evidence_required levels without bool('low') truthiness bugs."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("high", "moderate", "true", "yes", "1"):
            return True
        if norm in ("low", "none", "false", "no", "0", ""):
            return False
    return task_type in ("document_qa", "current_facts", "technical_diagnosis")


def extract_arithmetic_expression(query: str) -> Optional[str]:
    """Extract and validate an arithmetic expression from raw or natural-language queries."""
    stripped = query.strip()
    if not stripped:
        return None
    stripped_eq = re.sub(r"\s*=\s*\??$", "", stripped).strip()

    candidate: Optional[str] = None
    if _ARITHMETIC_RE.match(stripped_eq) and any(ch in stripped_eq for ch in "+-*/%"):
        candidate = stripped_eq
    else:
        match = _NL_ARITH_PREFIX_RE.match(stripped)
        if match:
            inner = match.group(1).strip()
            if _ARITHMETIC_RE.match(inner) and any(ch in inner for ch in "+-*/%"):
                candidate = inner

    if candidate is None:
        return None

    try:
        eval_arithmetic(candidate)
        return candidate
    except ZeroDivisionError:
        return candidate
    except (CalculatorError, SyntaxError, ValueError):
        return None


class RequestAnalyzer:
    """Deterministic request analyzer."""

    def analyze(
        self,
        query: str,
        mode: str = "balanced",
        files: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Analyze a request and return classification + routing hints."""
        q = query.strip()
        files = files or []

        extracted_expr = extract_arithmetic_expression(q)
        task_type = self._classify_task_type(q, files, extracted_expr)
        is_comparison = bool(
            task_type != "arithmetic"
            and re.search(
                r"\b(compare|versus|vs\.?|difference\s+between|trade[\s-]?offs?\s+between)\b",
                q,
                re.IGNORECASE,
            )
        )
        target_entities = extract_target_entities(q) if task_type != "arithmetic" else []
        required_dimensions = (
            extract_required_dimensions(q, is_comparison=is_comparison)
            if task_type != "arithmetic"
            else []
        )
        complexity = self._estimate_complexity(task_type, q, files)
        risk = self._estimate_risk(task_type, q)
        evidence_required = self._estimate_evidence_required(
            task_type, risk, is_comparison=is_comparison, required_dimensions=required_dimensions
        )
        modalities = self._detect_modalities(q, files)
        freshness_needed = bool(_CURRENT_FACTS_HINTS.search(q))
        ambiguity = self._estimate_ambiguity(q, task_type, files)
        clarification_needed = (
            ambiguity == "high"
            and len(q.split()) <= 10
            and task_type == "general"
            and not files
        )
        suggested_mode = self._suggest_mode(mode, complexity, risk, ambiguity)
        required_capabilities = self._derive_required_capabilities(
            task_type=task_type,
            complexity=complexity,
            risk=risk,
            modalities=modalities,
            mode=suggested_mode,
            clarification_needed=clarification_needed,
        )
        if clarification_needed:
            deliverable_type = "clarification"
        elif task_type == "arithmetic":
            deliverable_type = "numeric_result"
        elif is_comparison:
            deliverable_type = "comparison"
        else:
            deliverable_type = task_type

        return {
            "task_type": task_type,
            "complexity": complexity,
            "evidence_required": evidence_required,
            "risk": risk,
            "modalities": modalities,
            "freshness_needed": freshness_needed,
            "ambiguity": ambiguity,
            "clarification_needed": clarification_needed,
            "suggested_mode": suggested_mode,
            "required_capabilities": required_capabilities,
            "extracted_expression": extracted_expr,
            "is_comparison": is_comparison,
            "target_entities": target_entities,
            "required_dimensions": required_dimensions,
            "deliverable_type": deliverable_type,
            "risk_separate_from_complexity": True,
        }

    def _classify_task_type(
        self,
        query: str,
        files: List[Dict[str, Any]],
        extracted_expr: Optional[str] = None,
    ) -> TaskType:
        if extracted_expr is not None:
            return "arithmetic"
        stripped = query.strip()
        if _DIAGNOSIS_HINTS.search(stripped):
            return "technical_diagnosis"
        has_doc_file = any(
            not (
                (f.get("mime_type") or "").lower().startswith("image/")
                or (f.get("mime_type") or "").lower().startswith("audio/")
            )
            for f in (files or [])
        )
        if has_doc_file or _DOCUMENT_HINTS.search(stripped):
            return "document_qa"
        if _CURRENT_FACTS_HINTS.search(stripped):
            return "current_facts"
        return "general"

    def _estimate_complexity(
        self, task_type: TaskType, query: str, files: List[Dict[str, Any]]
    ) -> Complexity:
        if task_type == "arithmetic":
            return "low"
        signals = len(_COMPLEXITY_SIGNAL_RE.findall(query))
        q_marks = query.count("?")
        multi_clause = q_marks >= 2 or ";" in query or "\n" in query.strip()
        structural_reasoning = bool(
            re.search(
                r"\b(if\b.{5,}\bthen\b|given\s+that|assuming|what\s+happens\s+when|"
                r"how\s+does.{3,}(?:affect|impact|cause)|explain\s+why\b|root\s+cause|"
                r"step\s*\d+|(?:^|\n)\s*\d+\.)",
                query,
                re.IGNORECASE,
            )
        )
        multi_part_conj = bool(
            re.search(
                r"\b(and\s+(?:explain|compare|verify|identify|recommend|determine)|as\s+well\s+as)\b",
                query,
                re.IGNORECASE,
            )
        )
        if task_type in ("technical_diagnosis", "document_qa", "current_facts") or len(files) > 0:
            if (
                len(query) > 220
                or len(files) > 3
                or (signals >= 2 and len(query) >= 70)
                or (structural_reasoning and (signals >= 1 or multi_part_conj))
            ):
                return "high"
            return "moderate"
        if (
            len(query) > 200
            or (signals >= 2 and len(query) >= 60)
            or (multi_clause and len(query) >= 45)
            or (structural_reasoning and multi_part_conj)
        ):
            return "high"
        if (signals >= 1 and len(query) >= 55) or structural_reasoning or multi_part_conj:
            return "moderate"
        return "low"

    def _estimate_evidence_required(
        self,
        task_type: TaskType,
        risk: Risk,
        *,
        is_comparison: bool = False,
        required_dimensions: Optional[List[str]] = None,
    ) -> str:
        if task_type in ("technical_diagnosis", "document_qa", "current_facts"):
            return "high" if risk == "high" else "moderate"
        if is_comparison and len(required_dimensions or []) >= 2:
            return "high" if risk == "high" else "moderate"
        if risk == "high":
            return "high"
        return "low"

    def _estimate_risk(self, task_type: TaskType, query: str) -> Risk:
        """Risk is independent of complexity. A simple question can be high-risk."""
        q_lower = query.lower()
        if any(re.search(rf"\b{re.escape(term)}\b", q_lower) for term in HIGH_RISK_TERMS):
            return "high"
        if task_type in ("technical_diagnosis", "current_facts", "document_qa"):
            return "moderate"
        return "low"

    def _detect_modalities(
        self, query: str, files: List[Dict[str, Any]]
    ) -> List[Modality]:
        modalities: List[Modality] = ["text"]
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

    def _estimate_ambiguity(
        self, query: str, task_type: TaskType, files: Optional[List[Dict[str, Any]]] = None
    ) -> Ambiguity:
        if task_type == "arithmetic":
            return "low"
        q = query.strip()
        words = q.split()
        ambiguous_terms = ["maybe", "perhaps", "unclear", "not sure", "vague", "it depends"]
        if any(t in q.lower() for t in ambiguous_terms):
            return "high"
        if (
            task_type == "general"
            and not files
            and len(words) <= 5
            and _DEICTIC_PRONOUN_RE.search(q)
            and not _CONCRETE_TOPIC_RE.search(q)
        ):
            return "high"
        if len(q) < 10:
            return "moderate"
        return "low"

    def _derive_required_capabilities(
        self,
        *,
        task_type: TaskType,
        complexity: Complexity,
        risk: Risk,
        modalities: List[Modality],
        mode: str,
        clarification_needed: bool,
    ) -> List[str]:
        if clarification_needed:
            return ["clarification_prompting"]
        if task_type == "arithmetic":
            return ["deterministic_arithmetic"]
        caps: List[str] = []
        if "vision" in modalities or "audio" in modalities:
            caps.append("media_inspection")
        if task_type == "technical_diagnosis":
            caps.extend(["parallel_log_doc_retrieval", "root_cause_synthesis"])
        elif task_type == "document_qa":
            caps.extend(["document_retrieval", "cited_synthesis"])
        elif task_type == "current_facts":
            caps.extend(["fresh_source_retrieval", "cited_synthesis"])
        elif complexity == "high" or risk == "high" or mode == "high_assurance":
            caps.append("stronger_reasoning")
        else:
            caps.append("lightweight_reasoning")
        if risk == "high" or mode == "high_assurance" or (task_type == "technical_diagnosis" and mode != "fast"):
            caps.append("independent_verification")
        return caps

    def _suggest_mode(
        self, user_mode: str, complexity: Complexity, risk: Risk, ambiguity: Ambiguity
    ) -> str:
        """User mode is the default; escalate if risk/ambiguity demands it."""
        if user_mode == "high_assurance":
            return "high_assurance"
        if risk == "high" or ambiguity == "high":
            return "high_assurance"
        if complexity == "high":
            return "balanced"
        return user_mode


class AnalysisResult:
    """Typed wrapper around analyzer output."""

    def __init__(self, data: Dict[str, Any]) -> None:
        self.task_type: TaskType = data["task_type"]
        self.complexity: Complexity = data["complexity"]
        self.risk: Risk = data["risk"]
        self.modalities: List[Modality] = data["modalities"]
        self.freshness_needed: bool = data["freshness_needed"]
        self.ambiguity: Ambiguity = data["ambiguity"]
        self.suggested_mode: str = data["suggested_mode"]
        self.extracted_expression: Optional[str] = data.get("extracted_expression")
