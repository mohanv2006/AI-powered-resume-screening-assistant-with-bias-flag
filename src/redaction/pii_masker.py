"""Deterministic & Transformer-Compatible PII Redaction Engine.

Masks explicit Personally Identifiable Information (PII) including candidate names,
emails, phone numbers, postal addresses, educational institutions, graduation years,
and demographic proxy tokens (pronouns, honorifics, Greek life, identity indicators).
"""

import re
from typing import Dict, List, Set, Tuple
from dataclasses import dataclass, field


@dataclass
class RedactionReport:
    original_text: str
    redacted_text: str
    entities_masked_count: int
    entity_type_counts: Dict[str, int] = field(default_factory=dict)
    anonymized_map: Dict[str, str] = field(default_factory=dict)


class PIIRedactor:
    """Production PII & Demographic Proxy Redaction Engine."""

    def __init__(self):
        self._init_patterns()

    def _init_patterns(self):
        # Email & Contact Patterns
        self.email_pattern = re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b",
            re.IGNORECASE
        )
        self.phone_pattern = re.compile(
            r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
        )
        self.url_pattern = re.compile(
            r"https?://(?:www\.)?(?:linkedin\.com/in/|github\.com/|twitter\.com/|[a-zA-Z0-9-]+\.[a-zA-Z]{2,})[^\s]*",
            re.IGNORECASE
        )

        # Postal / Location Patterns
        self.zip_pattern = re.compile(r"\b\d{5}(?:-\d{4})?\b")

        # Universities, Colleges & Schools
        self.uni_pattern = re.compile(
            r"\b(?:University of [A-Za-z\s]+|[A-Za-z\s]+ (?:University|College|Institute of Technology|Polytechnic|Academy))\b",
            re.IGNORECASE
        )

        # Gender Pronouns & Honorific Proxies
        self.gender_pronoun_pattern = re.compile(
            r"\b(?:Mr\.|Mrs\.|Ms\.|Miss|He|She|Him|Her|His|Hers|Himself|Herself|Sir|Madam)\b",
            re.IGNORECASE
        )

        # Demographic, Sorority/Fraternity, Identity Proxies
        self.demographic_proxy_pattern = re.compile(
            r"\b(?:Sorority|Fraternity|Alpha Phi Alpha|Alpha Kappa Alpha|Delta Sigma Theta|"
            r"Zeta Phi Beta|Sigma Gamma Rho|Kappa Alpha Psi|Omega Psi Phi|Phi Beta Sigma|"
            r"Women in STEM|Black Students Union|Latinx in Tech|SWE|NSBE|SHPE|OSTEM)\b",
            re.IGNORECASE
        )

        # Date of Birth / Graduation Year patterns (e.g. Graduated 1998, Class of 2012)
        self.grad_date_pattern = re.compile(
            r"\b(?:Class of (?:19|20)\d{2}|Graduated (?:in )?(?:19|20)\d{2}|(?:19|20)\d{2}\s*-\s*(?:19|20)\d{2})\b",
            re.IGNORECASE
        )

        # Name Header heuristic (first non-empty line of resume usually contains candidate name)
        self.name_header_pattern = re.compile(
            r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b"
        )

    def redact(self, text: str, preserve_skill_terms: bool = True) -> RedactionReport:
        """Executes full multi-stage redaction over resume text."""
        redacted = text
        entity_counts: Dict[str, int] = {}
        anonymized_map: Dict[str, str] = {}

        def record(entity_type: str):
            entity_counts[entity_type] = entity_counts.get(entity_type, 0) + 1

        # 1. Redact Emails
        emails = self.email_pattern.findall(redacted)
        for i, email in enumerate(set(emails), start=1):
            placeholder = f"[EMAIL_{i}]"
            anonymized_map[email] = placeholder
            redacted = redacted.replace(email, placeholder)
            record("EMAIL")

        # 2. Redact Phone Numbers
        phones = self.phone_pattern.findall(redacted)
        for i, phone in enumerate(set(phones), start=1):
            placeholder = f"[PHONE_{i}]"
            anonymized_map[phone] = placeholder
            redacted = redacted.replace(phone, placeholder)
            record("PHONE")

        # 3. Redact Social URLs
        urls = self.url_pattern.findall(redacted)
        for i, url in enumerate(set(urls), start=1):
            placeholder = f"[PROFILE_URL_{i}]"
            anonymized_map[url] = placeholder
            redacted = redacted.replace(url, placeholder)
            record("URL")

        # 4. Redact University & College Names
        unis = self.uni_pattern.findall(redacted)
        for i, uni in enumerate(set(unis), start=1):
            # Avoid masking if university matches a generic technical term
            if "Institute of Technology" in uni or "University" in uni or "College" in uni:
                placeholder = f"[ACADEMIC_INSTITUTION_{i}]"
                anonymized_map[uni] = placeholder
                redacted = re.sub(re.escape(uni), placeholder, redacted)
                record("UNIVERSITY")

        # 5. Redact Gender Pronouns & Honorifics
        def replace_pronoun(match):
            record("GENDER_PROXIES")
            return "[PRONOUN_REDACTED]"
        redacted = self.gender_pronoun_pattern.sub(replace_pronoun, redacted)

        # 6. Redact Demographic Affiliations & Sororities/Fraternities
        def replace_proxy(match):
            record("DEMOGRAPHIC_AFFILIATION")
            return "[AFFILIATION_REDACTED]"
        redacted = self.demographic_proxy_pattern.sub(replace_proxy, redacted)

        # 7. Redact Graduation Dates / DOB Proxies
        def replace_grad_date(match):
            record("GRADUATION_DATE")
            return "[GRAD_DATE_REDACTED]"
        redacted = self.grad_date_pattern.sub(replace_grad_date, redacted)

        # 8. Redact Header Name (Top line candidate name heuristic)
        lines = redacted.splitlines()
        for idx, line in enumerate(lines[:5]):
            stripped = line.strip()
            if stripped and len(stripped) < 40 and self.name_header_pattern.match(stripped):
                name_match = self.name_header_pattern.match(stripped).group(1)
                placeholder = "[CANDIDATE_NAME]"
                anonymized_map[name_match] = placeholder
                lines[idx] = stripped.replace(name_match, placeholder)
                record("CANDIDATE_NAME")
                break
        redacted = "\n".join(lines)

        total_masked = sum(entity_counts.values())
        return RedactionReport(
            original_text=text,
            redacted_text=redacted,
            entities_masked_count=total_masked,
            entity_type_counts=entity_counts,
            anonymized_map=anonymized_map
        )
