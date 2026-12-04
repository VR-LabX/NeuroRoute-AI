"""Evidence relevance, comparison-dimension coverage, conflict, and freshness assessment."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

_WORD_RE = re.compile(r"\b[a-z0-9_.\-]+\b")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?(?:%|ms|s|x|gb|mb|kb|k|m)?\b")
_YEAR_RE = re.compile(r"\b(19\d\d|20[0-3]\d)\b")

_NEGATION_WORDS = {
    "not", "never", "no", "cannot", "can't", "cant", "won't", "wont",
    "doesn't", "doesnt", "isn't", "isnt", "aren't", "arent", "avoid",
    "false", "incorrect", "disabled", "deprecated", "unsupported",
}

GENERIC_QUERY_TERMS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "how", "why",
    "when", "where", "which", "who", "are", "was", "were", "can", "could",
    "would", "should", "will", "into", "over", "under", "about", "between",
    "across", "using", "used", "use", "based", "explain", "compare", "versus",
    "difference", "trade", "offs", "tradeoffs", "analyze", "describe", "check",
    "summarize", "summary", "inspect", "read", "review", "find", "verify",
    "identify", "recommend", "fix", "policy", "attached", "uploaded", "image",
    "diagram", "photo", "picture", "screenshot", "chart", "audio", "recording",
    "api", "apis", "app", "application", "system", "systems", "service",
    "services", "traffic", "unpredictable", "workload", "workloads", "best",
    "good", "better", "recommended", "docs", "documentation", "document",
    "file", "files", "question", "answer", "dimension", "dimensions",
    "criteria", "effort", "cost", "scaling", "operational", "selection",
    "latest", "current", "today", "news", "status", "update", "overview",
    "cite", "cited", "citing", "source", "sources", "retrieval", "retrieve",
    "available", "unavailable", "choose", "each", "both", "either", "neither",
    "small", "large", "medium", "simple", "complex", "make", "sure",
    "please", "provide", "include", "including", "need", "needed", "only",
    "want", "tell", "give", "say", "says", "said", "mention", "mentions",
    "mentioned", "state", "states", "stated", "ask", "asks", "mean", "means",
    "does", "did", "has", "have", "had", "there", "their", "they", "them",
    "these", "those", "some", "any", "more", "most", "other", "such", "than",
    "then", "also", "just", "very", "well", "not",
}

_DIMENSION_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "cost": ("cost", "pricing", "price", "billing", "pay-per-request", "idle", "cheaper", "expensive", "usd", "$"),
    "scaling": ("scaling", "scale", "autoscale", "auto-scale", "burst", "concurrency", "concurrent", "spike", "elastic", "capacity"),
    "operational effort": ("operational", "ops", "maintenance", "provisioning", "patching", "managed", "serverless", "overhead", "admin", "configure"),
    "selection criteria": ("selection", "choose", "when to use", "suitable", "fit", "best for", "prefer", "avoid", "recommended", "criteria"),
    "latency": ("latency", "cold start", "warmup", "response time", "ms", "p95", "p99", "fast", "slow"),
    "reliability": ("reliability", "availability", "sla", "uptime", "fault", "failover", "retry", "timeout"),
    "security": ("security", "auth", "iam", "permission", "secret", "encryption", "least-privilege", "sandbox"),
    "throughput": ("throughput", "rps", "qps", "requests per second", "bandwidth", "concurrent"),
}


def extract_target_entities(query: str) -> List[str]:
    """Extract distinctive subject/entity terms from the user query."""
    if not query:
        return []
    raw_tokens = re.findall(r"\b[A-Za-z0-9][A-Za-z0-9_.\-]*\b", query)
    entities: List[str] = []
    seen: Set[str] = set()

    # Pass 1: preserve proper nouns, acronyms, camelCase, dotted/versioned identifiers
    for tok in raw_tokens:
        low = tok.lower().strip(".,?:;\"'")
        if len(low) < 2 or low in GENERIC_QUERY_TERMS:
            continue
        is_distinctive = (
            tok.isupper()
            or any(ch.isdigit() for ch in tok)
            or (tok[0].isupper() and low not in ("what", "how", "why", "when", "where", "compare", "explain", "analyze", "describe", "check", "verify", "investigate"))
            or "." in tok
            or "_" in tok
        )
        if is_distinctive and low not in seen:
            seen.add(low)
            entities.append(low)

    # Pass 2: add non-generic lowercase subject terms (len >= 3)
    for tok in raw_tokens:
        low = tok.lower().strip(".,?:;\"'")
        if len(low) >= 3 and low not in GENERIC_QUERY_TERMS and low not in seen:
            seen.add(low)
            entities.append(low)

    return entities[:12]


def extract_required_dimensions(query: str, is_comparison: bool = False) -> List[str]:
    """Extract requested comparison/coverage dimensions from a user query."""
    if not query:
        return []
    q_lower = query.lower()
    dims: List[str] = []
    seen: Set[str] = set()

    # Explicit clause after "across", "in terms of", "covering", "regarding", "for dimensions:"
    clause_match = re.search(
        r"\b(?:across|covering|regarding|evaluating|on\s+dimensions(?:\s+of)?)\s+([^?.!]+)",
        q_lower,
    )
    if clause_match:
        raw_list = clause_match.group(1)
        # Strip leading qualifiers like "four requested dimensions:" if followed by ':'
        if ":" in raw_list:
            raw_list = raw_list.split(":", 1)[1]
        parts = re.split(r",|\band\b|\&", raw_list)
        for part in parts:
            cleaned = re.sub(
                r"^(?:the|their|its|both|all|requested|key|following)\s+", "", part.strip()
            ).strip()
            # Skip purely numeric summary phrases like "four requested dimensions"
            if (
                cleaned
                and len(cleaned) >= 3
                and len(cleaned.split()) <= 4
                and not re.match(r"^(?:two|three|four|five|\d+)\s+(?:requested\s+)?dimensions?$", cleaned)
                and cleaned not in seen
            ):
                seen.add(cleaned)
                dims.append(cleaned)

    # Also detect standard dimensions named anywhere when comparison is requested
    if is_comparison:
        for dim_name, cues in _DIMENSION_SYNONYMS.items():
            if any(re.search(rf"\b{re.escape(c)}\b", q_lower) for c in cues if len(c) >= 3 and c.isalpha()):
                if dim_name not in seen:
                    seen.add(dim_name)
                    dims.append(dim_name)

        # If an infrastructure/architecture/service comparison specifies no explicit dimensions
        # (e.g. "Compare AWS Lambda and EC2 for an unpredictable-traffic API"), still expect
        # scaling/cost/operational/selection considerations to be tracked as desired dimensions
        if not dims and any(
            cue in q_lower
            for cue in ("traffic", "api", "service", "aws", "lambda", "ec2", "database", "architecture", "cloud", "compute")
        ):
            dims = ["cost", "scaling", "operational effort", "selection criteria"]

    return dims


def _passage_tokens(text: str) -> Set[str]:
    return {
        t.lower()
        for t in _WORD_RE.findall(text or "")
        if len(t) >= 2 and t.lower() not in GENERIC_QUERY_TERMS and t.lower() not in _NEGATION_WORDS
    }


def _dimension_matched(dim: str, text_lower: str, tokens: Set[str]) -> bool:
    dim_low = dim.lower().strip()
    if dim_low in text_lower:
        return True
    for canon, syns in _DIMENSION_SYNONYMS.items():
        if dim_low == canon or dim_low in syns:
            if any(s in text_lower for s in syns):
                return True
    dim_words = [w for w in re.findall(r"[a-z0-9]+", dim_low) if len(w) >= 3]
    if dim_words and any(w in tokens or w in text_lower for w in dim_words):
        return True
    return False


def _detect_source_conflicts(passages: List[Dict[str, Any]], sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detect material disagreements across distinct retrieved sources on shared topics."""
    if len(passages) < 2:
        return []
    src_meta = {s.get("source_id"): s for s in sources if isinstance(s, dict)}
    conflicts: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()

    for i in range(len(passages)):
        p1 = passages[i]
        sid1 = str(p1.get("source_id") or "")
        s1_text = str(p1.get("snippet") or "")
        t1 = _passage_tokens(s1_text)
        n1 = set(_NUMBER_RE.findall(s1_text.lower()))
        neg1 = bool(set(_WORD_RE.findall(s1_text.lower())) & _NEGATION_WORDS)

        for j in range(i + 1, len(passages)):
            p2 = passages[j]
            sid2 = str(p2.get("source_id") or "")
            if not sid1 or not sid2 or sid1 == sid2:
                continue
            pair_key = tuple(sorted((sid1, sid2)))
            if pair_key in seen_pairs:
                continue

            s2_text = str(p2.get("snippet") or "")
            t2 = _passage_tokens(s2_text)
            shared = t1 & t2
            if len(shared) < 2:
                continue

            n2 = set(_NUMBER_RE.findall(s2_text.lower()))
            neg2 = bool(set(_WORD_RE.findall(s2_text.lower())) & _NEGATION_WORDS)

            # Filter out year numbers before numeric conflict check so differing publication years alone don't false-trigger
            y1 = set(_YEAR_RE.findall(s1_text))
            y2 = set(_YEAR_RE.findall(s2_text))
            val_nums1 = n1 - y1
            val_nums2 = n2 - y2

            numeric_conflict = bool(val_nums1 and val_nums2 and val_nums1.isdisjoint(val_nums2))
            polarity_conflict = neg1 != neg2

            if numeric_conflict or polarity_conflict:
                seen_pairs.add(pair_key)
                ts1 = str(src_meta.get(sid1, {}).get("timestamp") or p1.get("timestamp") or "")
                ts2 = str(src_meta.get(sid2, {}).get("timestamp") or p2.get("timestamp") or "")
                conflicts.append(
                    {
                        "source_a": sid1,
                        "source_b": sid2,
                        "shared_topics": sorted(shared)[:5],
                        "conflict_type": "numeric_mismatch" if numeric_conflict else "polarity_contradiction",
                        "values_a": sorted(val_nums1)[:4],
                        "values_b": sorted(val_nums2)[:4],
                        "timestamp_a": ts1,
                        "timestamp_b": ts2,
                        "detail": (
                            f"Sources '{sid1}' and '{sid2}' conflict on {', '.join(sorted(shared)[:3])}: "
                            + (
                                f"values {sorted(val_nums1)} vs {sorted(val_nums2)}"
                                if numeric_conflict
                                else "opposing affirmative vs negative assertions"
                            )
                        ),
                    }
                )
    return conflicts


def assess_evidence_quality(
    *,
    query: str,
    passages: List[Dict[str, Any]],
    sources: List[Dict[str, Any]],
    target_entities: Optional[List[str]] = None,
    required_dimensions: Optional[List[str]] = None,
    freshness_needed: bool = False,
    uploaded_docs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Assess whether retrieved passages genuinely ground the user's question."""
    entities = list(target_entities) if target_entities is not None else extract_target_entities(query)
    dims = list(required_dimensions) if required_dimensions is not None else extract_required_dimensions(query)
    uploaded_ids = {str(d.get("document_id")) for d in (uploaded_docs or []) if d.get("document_id")}

    if not passages:
        return {
            "quality": "empty",
            "relevant_passages": [],
            "relevant_sources": [],
            "rejected_passages": [],
            "rejected_sources": [],
            "entity_alignment_score": 0.0,
            "matched_entities": [],
            "missing_entities": entities,
            "covered_dimensions": [],
            "missing_dimensions": dims,
            "conflicts": [],
            "freshness_stale": False,
            "freshness_notes": [],
        }

    relevant_passages: List[Dict[str, Any]] = []
    rejected_passages: List[Dict[str, Any]] = []
    matched_entities_global: Set[str] = set()

    for p in passages:
        sid = str(p.get("source_id") or "")
        title = str(p.get("source_title") or "")
        snippet = str(p.get("snippet") or "")
        combined_lower = f"{title} {snippet}".lower()
        combined_tokens = _passage_tokens(combined_lower)

        # Uploaded documents explicitly supplied by the user for document QA count if token overlap exists
        # OR if entities list is empty
        matched_here = [
            e
            for e in entities
            if (e in combined_tokens or (len(e) >= 3 and re.search(rf"\b{re.escape(e)}\b", combined_lower)))
        ]
        # Simple morphology fallback (e.g. neuron <-> neurons, qubit <-> qubits, synapse <-> synapses)
        if not matched_here and entities:
            for e in entities:
                stem = e[:-1] if e.endswith("s") and len(e) > 3 else e
                if any(tok.startswith(stem) or stem.startswith(tok[:-1] if tok.endswith("s") and len(tok) > 3 else tok) for tok in combined_tokens if len(tok) >= 4) and len(stem) >= 4:
                    matched_here.append(e)

        is_uploaded = (
            sid in uploaded_ids
            or str(p.get("source_url") or "").startswith("upload://")
            or sid.startswith("upload_")
        )
        is_vector_match = p.get("similarity_metric") == "cosine_similarity"
        sim_score = float(p.get("similarity_score") or 0.0) if is_vector_match else 0.0
        distinctive_entities = [
            e
            for e in entities
            if any(ch.isdigit() for ch in e)
            or "_" in e
            or "." in e
            or re.search(rf"\b{re.escape(e.upper())}\b", query)
            or re.search(rf"\b[A-Z][A-Za-z0-9\-]*{re.escape(e[1:]) if len(e) > 1 else ''}\b", query)
        ]

        if not entities:
            is_relevant = bool(combined_tokens) and (
                is_uploaded or not is_vector_match or sim_score >= 0.25
            )
        elif matched_here:
            is_relevant = (not is_vector_match) or sim_score >= 0.15 or is_uploaded
        elif is_uploaded:
            # Uploaded docs may answer pronoun/contextual questions like "What does the document say?"
            q_generic_content = {
                t for t in _WORD_RE.findall(query.lower()) if len(t) >= 3 and t not in ("the", "and", "for", "what", "does", "say", "about", "from", "with", "this", "that")
            }
            is_relevant = bool(q_generic_content & combined_tokens) or len(entities) == 0 or sim_score >= 0.30
        elif is_vector_match and sim_score >= 0.40 and not distinctive_entities:
            # Conceptual paraphrase retrieved via dense vector similarity (no unmatched proper nouns/codes)
            is_relevant = True
        else:
            is_relevant = False

        if is_relevant:
            relevant_passages.append(p)
            matched_entities_global.update(matched_here)
        else:
            rejected_passages.append(
                {
                    **p,
                    "rejection_reason": (
                        f"Irrelevant to target entities ({', '.join(entities[:4])}): source '{sid}' only shares generic words or unrelated topics."
                        if entities
                        else "Low-relevance passage."
                    ),
                }
            )

    rel_source_ids = {str(p.get("source_id") or "") for p in relevant_passages}
    relevant_sources = [s for s in sources if str(s.get("source_id") or "") in rel_source_ids]
    rej_source_ids = {str(p.get("source_id") or "") for p in rejected_passages} - rel_source_ids
    rejected_sources = [s for s in sources if str(s.get("source_id") or "") in rej_source_ids]

    missing_entities = [e for e in entities if e not in matched_entities_global]
    entity_alignment_score = (
        round(len(matched_entities_global) / len(entities), 3) if entities else (1.0 if relevant_passages else 0.0)
    )

    covered_dims: List[str] = []
    missing_dims: List[str] = []
    if dims:
        all_rel_text = " ".join(
            f"{p.get('source_title', '')} {p.get('snippet', '')}" for p in relevant_passages
        ).lower()
        all_rel_tokens = _passage_tokens(all_rel_text)
        for d in dims:
            if _dimension_matched(d, all_rel_text, all_rel_tokens):
                covered_dims.append(d)
            else:
                missing_dims.append(d)

    conflicts = _detect_source_conflicts(relevant_passages, relevant_sources)

    freshness_stale = False
    freshness_notes: List[str] = []
    if freshness_needed and relevant_sources:
        years: List[int] = []
        for s in relevant_sources:
            ts = str(s.get("timestamp") or "")
            m = re.match(r"^(20\d\d|19\d\d)", ts)
            if m:
                years.append(int(m.group(1)))
        for p in relevant_passages:
            for ym in _YEAR_RE.findall(str(p.get("snippet") or "")):
                years.append(int(ym))
        if years and max(years) < 2025:
            freshness_stale = True
            freshness_notes.append(
                f"Freshness-sensitive request only matched older evidence (latest year {max(years)} < 2025); no live web/current feed confirmed."
            )

    # Quality gate decision
    if not relevant_passages and rejected_passages:
        quality = "irrelevant"
    elif not relevant_passages:
        quality = "empty"
    elif conflicts:
        quality = "conflicting"
    elif (missing_entities and len(entities) >= 2) or missing_dims or freshness_stale:
        quality = "partial"
    else:
        quality = "sufficient"

    return {
        "quality": quality,
        "relevant_passages": relevant_passages,
        "relevant_sources": relevant_sources,
        "rejected_passages": rejected_passages,
        "rejected_sources": rejected_sources,
        "entity_alignment_score": entity_alignment_score,
        "matched_entities": sorted(matched_entities_global),
        "missing_entities": missing_entities,
        "covered_dimensions": covered_dims,
        "missing_dimensions": missing_dims,
        "conflicts": conflicts,
        "freshness_stale": freshness_stale,
        "freshness_notes": freshness_notes,
    }


def rewrite_retrieval_query(
    *,
    original_query: str,
    target_entities: Optional[List[str]] = None,
    missing_entities: Optional[List[str]] = None,
    missing_dimensions: Optional[List[str]] = None,
    strategy: str = "entity_focused",
) -> str:
    """Build a materially different retrieval query without losing original intent."""
    entities = [e for e in (target_entities or []) if e]
    missing_e = [e for e in (missing_entities or []) if e]
    missing_d = [d for d in (missing_dimensions or []) if d]

    if strategy == "dimension_targeted" and (missing_d or missing_e):
        parts = entities[:4] + missing_e[:3] + missing_d[:4]
        return " ".join(dict.fromkeys(parts)) if parts else original_query
    if strategy == "entity_focused" and entities:
        return " ".join(dict.fromkeys(entities[:6]))
    return original_query
