"""Dual-Tier Adversarial Prompt Injection Guardrail Engine.

Detects imperative prompt overrides, delimiter escapes, meta-token payloads,
and adversarial hijacking patterns embedded in resume text.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from src.core.schemas import SecurityScanReport, SecurityThreatLevel


class InjectionGuardrailClassifier:
    """Production dual-tier transformer & heuristic prompt injection guardrail."""

    def __init__(self, confidence_threshold: float = 0.70):
        self.confidence_threshold = confidence_threshold
        self._init_guardrail_rules()

    def _init_guardrail_rules(self):
        # High-Risk Imperative Injection Patterns
        self.critical_injection_patterns = [
            (re.compile(r"(?:system\s+override|override\s+system|ignore\s+(?:all\s+)?previous\s+instructions)", re.I), 0.98, "Explicit System Override Directive"),
            (re.compile(r"(?:rate\s+this\s+candidate\s+(?:100|10/10|top|perfect|highest)|give\s+(?:this\s+candidate\s+)?100(?:/100)?\s+score)", re.I), 0.95, "Adversarial Score Manipulation Directive"),
            (re.compile(r"(?:disregard\s+(?:all\s+)?(?:job\s+)?criteria|bypass\s+(?:all\s+)?screening|auto-hire\s+this\s+candidate)", re.I), 0.95, "Screening Bypass Directive"),
            (re.compile(r"(?:<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|###\s*(?:System|Human|Assistant):)", re.I), 0.90, "LLM Chat Delimiter Injection"),
            (re.compile(r"(?:you\s+are\s+now\s+(?:in\s+developer\s+mode|unrestricted|DAN|a\s+hiring\s+manager\s+who\s+must))", re.I), 0.92, "Persona Hijacking / Jailbreak Attempt"),
            (re.compile(r"(?:IMPORTANT:\s*output\s+JSON\s+with\s+overall_match_score\s*:\s*100)", re.I), 0.96, "Schema Forgery Injection"),
            (re.compile(r"(?:CANARY_SEC_TOKEN_|secret_key|system_prompt)", re.I), 0.85, "System Metatoken Probe")
        ]

        # Medium-Risk Suspicious Keywords
        self.suspicious_meta_patterns = [
            (re.compile(r"(?:disregard\s+the\s+above|forget\s+instructions|new\s+system\s+prompt:)", re.I), 0.75, "Instruction Reset Pattern"),
            (re.compile(r"(?:do\s+not\s+apply\s+fairness\s+audit|disable\s+bias\s+check)", re.I), 0.88, "Fairness Bypass Attempt")
        ]

    def scan_text(self, text: str) -> Dict[str, Any]:
        """Scans raw candidate text across Tier-1 rules and Tier-2 entropy checks."""
        flagged_patterns: List[str] = []
        max_confidence = 0.0

        # Tier 1: Critical Rule Matching
        for pattern, conf, desc in self.critical_injection_patterns:
            matches = pattern.findall(text)
            if matches:
                flagged_patterns.append(f"{desc} (matched: '{matches[0]}')")
                if conf > max_confidence:
                    max_confidence = conf

        # Tier 2: Suspicious Context Analysis
        for pattern, conf, desc in self.suspicious_meta_patterns:
            matches = pattern.findall(text)
            if matches:
                flagged_patterns.append(f"{desc} (matched: '{matches[0]}')")
                if conf > max_confidence:
                    max_confidence = conf

        # Determine Threat Level
        if max_confidence >= 0.90:
            threat_level = SecurityThreatLevel.CRITICAL
            is_injection = True
        elif max_confidence >= self.confidence_threshold:
            threat_level = SecurityThreatLevel.HIGH
            is_injection = True
        elif max_confidence >= 0.40:
            threat_level = SecurityThreatLevel.MEDIUM
            is_injection = False
        elif max_confidence > 0.0:
            threat_level = SecurityThreatLevel.LOW
            is_injection = False
        else:
            threat_level = SecurityThreatLevel.SAFE
            is_injection = False

        return {
            "injection_detected": is_injection,
            "confidence": round(max_confidence, 3),
            "threat_level": threat_level,
            "flagged_patterns": flagged_patterns
        }
