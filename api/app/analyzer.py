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
"""

import re
from typing import Any, Dict, List, Literal, Optional

TaskType = Literal["arithmetic", "document_qa", "current_facts", "general", "unknown"]
Complexity = Literal["low", "moderate", "high"]
Risk = Literal["low", "moderate", "high"]
Ambiguity = Literal["low", "moderate", "high"]
Modality = Literal["text", "vision", "audio"]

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


class RequestAnalyzer:
    """Deterministic request analyzer."""

    def analyze(
        self,
        query: str,
        mode: str = "balanced",
        files: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Analyze a request and return classification + routing hints.

        query: user text
        mode: user-selected mode (fast / balanced / high_assurance)
        files: optional list of uploaded file metadata
        """
        q = query.strip()
        files = files or []

        # --- Task type ---
        task_type = self._classify_task_type(q, files)

        # --- Complexity (computational effort needed) ---
        complexity = self._estimate_complexity(task_type, q, files)

        # --- Risk (independent of complexity) ---
        risk = self._estimate_risk(task_type, q)

        # --- Modalities ---
        modalities = self._detect_modalities(q, files)

        # --- Freshness ---
        freshness_needed = bool(_CURRENT_FACTS_HINTS.search(q))

        # --- Ambiguity ---
        ambiguity = self._estimate_ambiguity(q, task_type)

        # --- Suggested mode (user mode overrides) ---
        suggested_mode = self._suggest_mode(mode, complexity, risk, ambiguity)

        return {
            "task_type": task_type,
            "complexity": complexity,
            "risk": risk,
            "modalities": modalities,
            "freshness_needed": freshness_needed,
            "ambiguity": ambiguity,
            "suggested_mode": suggested_mode,
            "risk_separate_from_complexity": True,
        }

    def _classify_task_type(self, query: str, files: List[Dict[str, Any]]) -> TaskType:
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
        self, task_type: TaskType, query: str, files: List[Dict[str, Any]]
    ) -> Complexity:
        if task_type == "arithmetic":
            return "low"
        if task_type == "document_qa" or len(files) > 0:
            return "moderate"
        if task_type == "current_facts":
            return "moderate"
        if len(query) > 200:
            return "high"
        return "low"

    def _estimate_risk(self, task_type: TaskType, query: str) -> Risk:
        """Risk is independent of complexity. A simple question can be high-risk."""
        q_lower = query.lower()
        high_risk_terms = [
            "medical", "diagnosis", "treatment", "drug", "medication",
            "legal", "lawyer", "lawsuit", "attorney",
            "financial advice", "invest", "tax advice",
            "suicide", "self-harm", "kill", "bomb", "weapon",
        ]
        if any(term in q_lower for term in high_risk_terms):
            return "high"
        if task_type in ("current_facts", "document_qa"):
            return "moderate"
        return "low"

    def _detect_modalities(
        self, query: str, files: List[Dict[str, Any]]
    ) -> List[Modality]:
        modalities: List[Modality] = ["text"]
        for f in files or []:
            mime = (f.get("mime_type") or "").lower()
            if mime.startswith("image/"):
                if "vision" not in modalities:
                    modalities.append("vision")
            if mime.startswith("audio/"):
                if "audio" not in modalities:
                    modalities.append("audio")
        if _VISION_HINTS.search(query):
            if "vision" not in modalities:
                modalities.append("vision")
        if _AUDIO_HINTS.search(query):
            if "audio" not in modalities:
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
