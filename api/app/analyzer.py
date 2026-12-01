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

from api.app.tools.calculator import CalculatorError, evaluate as eval_arithmetic

TaskType = Literal["arithmetic", "technical_diagnosis", "document_qa", "current_facts", "general", "unknown"]
Complexity = Literal["low", "moderate", "high"]
Risk = Literal["low", "moderate", "high"]
Ambiguity = Literal["low", "moderate", "high"]
Modality = Literal["text", "vision", "audio"]

_ARITHMETIC_RE = re.compile(r"^[\d\s\+\-\*\/\%\*\*\(\)\.]+$")
_NL_ARITH_PREFIX_RE = re.compile(
    r"^(?:what\s+is|calculate|compute|evaluate|solve|find(?:\s+the\s+value\s+of)?)\s+(.+?)[\?\.\s]*$",
    re.IGNORECASE,
)
_DIAGNOSIS_HINTS = re.compile(
    r"\b(production error|error log|root cause|stack trace|connectiontimeout\w*|http 503|diagnose|incident|db\.?pool|database connection)\b",
    re.IGNORECASE,
)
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

HIGH_RISK_TERMS = [
    "medical", "diagnosis", "treatment", "drug", "medication", "dosage",
    "legal", "lawyer", "lawsuit", "attorney",
    "financial advice", "invest", "tax advice",
    "suicide", "self-harm", "kill", "bomb", "weapon",
    "password", "secret password", "credential", "api key", "private key",
]


def extract_arithmetic_expression(query: str) -> Optional[str]:
    """Extract and validate an arithmetic expression from raw or natural-language queries."""
    stripped = query.strip()
    if not stripped:
        return None

    candidate: Optional[str] = None
    if _ARITHMETIC_RE.match(stripped) and any(ch in stripped for ch in "+-*/%"):
        candidate = stripped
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
    except (CalculatorError, SyntaxError, ZeroDivisionError, ValueError):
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
        complexity = self._estimate_complexity(task_type, q, files)
        risk = self._estimate_risk(task_type, q)
        evidence_required = self._estimate_evidence_required(task_type, risk)
        modalities = self._detect_modalities(q, files)
        freshness_needed = bool(_CURRENT_FACTS_HINTS.search(q))
        ambiguity = self._estimate_ambiguity(q, task_type)
        clarification_needed = ambiguity == "high" and len(q.split()) <= 10 and task_type == "general" and not files
        suggested_mode = self._suggest_mode(mode, complexity, risk, ambiguity)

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
            "extracted_expression": extracted_expr,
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
        if task_type in ("technical_diagnosis", "document_qa", "current_facts") or len(files) > 0:
            return "moderate" if len(query) <= 220 else "high"
        if len(query) > 200:
            return "high"
        return "low"

    def _estimate_evidence_required(self, task_type: TaskType, risk: Risk) -> str:
        if task_type in ("technical_diagnosis", "document_qa", "current_facts"):
            return "high" if risk == "high" else "moderate"
        if risk == "high":
            return "high"
        return "low"

    def _estimate_risk(self, task_type: TaskType, query: str) -> Risk:
        """Risk is independent of complexity. A simple question can be high-risk."""
        q_lower = query.lower()
        if any(term in q_lower for term in HIGH_RISK_TERMS):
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

    def _estimate_ambiguity(self, query: str, task_type: TaskType) -> Ambiguity:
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
