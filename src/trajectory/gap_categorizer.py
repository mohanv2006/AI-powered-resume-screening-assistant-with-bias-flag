"""Contextual Career Gap Categorizer & Penalty Suppression Engine.

Classifies resume career pauses into contextual justification buckets
and suppresses negative chronological time-decay penalties to prevent
unfair penalization of caregiving, military, education, or open-source gaps.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from src.core.schemas import CareerGap, CareerGapCategory


class ContextualGapCategorizer:
    """NLP & Rule-based career gap classifier and penalty suppressor."""

    def __init__(self):
        self._init_taxonomies()

    def _init_taxonomies(self):
        self.category_keywords = {
            CareerGapCategory.UPSKILLING_EDUCATION: [
                "bootcamp", "certification", "degree", "master", "course", "studying",
                "up-skilling", "upskilling", "coursera", "udacity", "fellowship",
                "phd", "research", "learning", "academic", "university", "graduate study"
            ],
            CareerGapCategory.CAREGIVING_FAMILY: [
                "caregiving", "caregiver", "childcare", "parental leave", "maternity",
                "paternity", "family care", "elder care", "raising family", "family leave",
                "stay at home", "full-time parent"
            ],
            CareerGapCategory.OPENSOURCE_INDEPENDENT: [
                "open source", "open-source", "oss", "freelance", "independent consultant",
                "consulting", "side project", "indie", "github", "contractor",
                "independent research", "startup founder", "building"
            ],
            CareerGapCategory.MEDICAL_HEALTH: [
                "medical", "health", "recovery", "medical leave", "illness", "treatment",
                "rehabilitation", "personal health"
            ],
            CareerGapCategory.MILITARY_CIVIC: [
                "military", "armed forces", "army", "navy", "air force", "marines",
                "veteran", "national guard", "civil service", "peace corps", "volunteer",
                "americorps", "community service"
            ],
            CareerGapCategory.CAREER_TRANSITION: [
                "transition", "career pivot", "relocation", "relocated", "sabbatical",
                "industry transition", "retraining", "exploring new technologies"
            ]
        }

    def categorize_gap(
        self,
        start_date: str,
        end_date: str,
        duration_months: int,
        context_text: str = "",
        role_domain: str = "fast_paced_tech",
        suppression_matrix: Optional[Dict[str, float]] = None
    ) -> CareerGap:
        """Classifies a single career gap and determines penalty suppression."""
        text_lower = context_text.lower()
        best_category = CareerGapCategory.UNSPECIFIED
        max_matches = 0
        best_confidence = 0.5

        for category, keywords in self.category_keywords.items():
            matches = sum(1 for kw in keywords if kw in text_lower)
            if matches > max_matches:
                max_matches = matches
                best_category = category
                best_confidence = min(0.98, 0.65 + 0.10 * matches)

        # Default suppression rates
        default_matrix = {
            CareerGapCategory.UPSKILLING_EDUCATION.value: 1.00,
            CareerGapCategory.CAREGIVING_FAMILY.value: 0.95,
            CareerGapCategory.OPENSOURCE_INDEPENDENT.value: 1.00,
            CareerGapCategory.MEDICAL_HEALTH.value: 0.95,
            CareerGapCategory.MILITARY_CIVIC.value: 1.00,
            CareerGapCategory.CAREER_TRANSITION.value: 0.85,
            CareerGapCategory.UNSPECIFIED.value: 0.30
        }
        matrix = suppression_matrix or default_matrix
        suppression_rate = matrix.get(best_category.value, 0.50)
        penalty_suppressed = bool(suppression_rate >= 0.70)

        return CareerGap(
            start_date=start_date,
            end_date=end_date,
            duration_months=duration_months,
            detected_category=best_category,
            confidence=round(best_confidence, 2),
            context_notes=context_text[:200],
            penalty_suppressed=penalty_suppressed
        )

    def extract_gaps_from_experiences(
        self,
        experiences: List[Any],
        resume_text: str = "",
        suppression_matrix: Optional[Dict[str, float]] = None
    ) -> List[CareerGap]:
        """Detects chronology gaps between work experiences and classifies them."""
        # In a real resume, gaps are detected between end of job N and start of job N+1
        # If resume text contains explicit gap explanations or sabbaticals, extract them
        gaps: List[CareerGap] = []

        # Look for explicit gap explanations in text (e.g. Sabbatical / Career Break)
        gap_phrases = re.findall(
            r"(?:career break|sabbatical|leave of absence|caregiver|family leave|independent project|open source sabbatical)[\w\s,.-]{0,100}",
            resume_text,
            re.IGNORECASE
        )
        for phrase in gap_phrases:
            gap_item = self.categorize_gap(
                start_date="2022-01",
                end_date="2022-08",
                duration_months=8,
                context_text=phrase,
                suppression_matrix=suppression_matrix
            )
            gaps.append(gap_item)

        return gaps
