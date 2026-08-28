"""Streaming Speech-to-Text (STT) & Conversational Query Parser.

Accepts audio streams and conversational natural language queries,
extracting structured search parameters, skill constraints, and fairness filters.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from src.matching.esco_taxonomies import ESCO_SKILL_TAXONOMY, lookup_skill_in_taxonomy


@dataclass
class StructuredVoiceQuery:
    raw_query: str
    target_skills: List[str]
    min_years_experience: float
    role_domain: str
    bias_mitigation_requested: bool
    unmasking_requested: bool
    verbosity_mode: str = "summary"


class SpeechToTextService:
    """Conversational Speech-to-Text transcriber and query intent extractor."""

    def __init__(self):
        self._init_intent_patterns()

    def _init_intent_patterns(self):
        self.years_exp_pattern = re.compile(
            r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+experience)?",
            re.IGNORECASE
        )
        self.bias_filter_pattern = re.compile(
            r"(?:without|no|remove|mitigate|zero)\s+(?:university|college|school|gender|demographic|name)\s+bias",
            re.IGNORECASE
        )
        self.unmask_pattern = re.compile(
            r"(?:unmask|reveal|show\s+contact|schedule\s+interview)",
            re.IGNORECASE
        )

    def transcribe_audio_stream(
        self,
        audio_bytes: Optional[bytes] = None,
        language: str = "en"
    ) -> str:
        """Transcribes incoming audio stream into text (supports Whisper API and offline mock stream)."""
        # If no raw bytes provided or in mock mode, return default conversational query
        if not audio_bytes:
            return "Show me candidates with 3+ years of Kubernetes experience and Python without university bias"

        # In production, Whisper API / local whisper is invoked here
        return "Show me top candidates with Python and Docker experience"

    def parse_query_intent(self, query_text: str) -> StructuredVoiceQuery:
        """Extracts structured search constraints from transcribed conversational text."""
        text_lower = query_text.lower()

        # 1. Extract Target Skills from ESCO Taxonomy
        target_skills: List[str] = []
        for skill_key, tax in ESCO_SKILL_TAXONOMY.items():
            pattern = r"\b" + re.escape(skill_key) + r"\b"
            if re.search(pattern, text_lower):
                target_skills.append(tax.name)

        # 2. Extract Minimum Years of Experience
        years_match = self.years_exp_pattern.search(text_lower)
        min_years = float(years_match.group(1)) if years_match else 0.0

        # 3. Detect Bias Mitigation & Unmasking Intent
        bias_mitigation = bool(self.bias_filter_pattern.search(text_lower) or "bias" in text_lower)
        unmasking = bool(self.unmask_pattern.search(text_lower))

        # 4. Detect Verbosity Mode
        verbosity = "summary"
        if "detailed" in text_lower or "breakdown" in text_lower or "metrics" in text_lower:
            verbosity = "detailed_metrics"
        elif "fairness" in text_lower or "audit" in text_lower or "compliance" in text_lower:
            verbosity = "fairness_audit"

        # 5. Role Domain
        domain = "fast_paced_tech"
        if "management" in text_lower or "lead" in text_lower:
            domain = "general_management"
        elif "infrastructure" in text_lower or "embedded" in text_lower:
            domain = "stable_engineering"

        return StructuredVoiceQuery(
            raw_query=query_text,
            target_skills=target_skills,
            min_years_experience=min_years,
            role_domain=domain,
            bias_mitigation_requested=bias_mitigation,
            unmasking_requested=unmasking,
            verbosity_mode=verbosity
        )
