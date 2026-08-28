"""Skill Acquisition Velocity & Non-Linear Trajectory Engine.

Computes the mathematical Skill Acquisition Velocity Index:
    V_skill = sum_{i in Skills} w_i * RecencyWeight(t_i) * ComplexityLevel(s_i)
with recency half-life kernels, active learning acceleration, and gap suppression.
"""

import math
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.core.schemas import (
    ParsedCandidateProfile,
    SkillItem,
    CareerGap,
    SkillVelocityResult
)
from src.matching.esco_taxonomies import lookup_skill_in_taxonomy
from src.trajectory.skill_dag import CompetencyDAG
from src.trajectory.sensitivity_config import SensitivityMatrixManager, RoleSensitivityProfile


class SkillVelocityEngine:
    """Mathematical computation engine for candidate skill acquisition velocity."""

    def __init__(self, sensitivity_manager: Optional[SensitivityMatrixManager] = None):
        self.sensitivity_manager = sensitivity_manager or SensitivityMatrixManager()
        self.competency_dag = CompetencyDAG()

    def compute_recency_weight(
        self,
        months_ago: float,
        half_life_months: float = 36.0,
        decay_alpha: float = 0.03
    ) -> float:
        """Calculates recency decay weight: RecencyWeight(t) = 2^(-delta_t / half_life)."""
        # Minimum baseline retention floor at 0.20 for foundational knowledge
        decay = math.pow(2.0, -max(0.0, months_ago) / max(1.0, half_life_months))
        return max(0.20, decay)

    def calculate_skill_velocity(
        self,
        candidate: ParsedCandidateProfile,
        role_domain: str = "fast_paced_tech"
    ) -> SkillVelocityResult:
        """Computes composite Skill Acquisition Velocity Index V_skill for candidate profile."""
        profile: RoleSensitivityProfile = self.sensitivity_manager.get_profile(role_domain)

        # Calculate total suppressed gap months
        suppressed_gap_months = sum(
            g.duration_months for g in candidate.career_gaps if g.penalty_suppressed
        )

        total_velocity_sum = 0.0
        recent_acquisitions_count = 0
        total_skills = len(candidate.skills)

        # Baseline chronological offset (assume evaluation date is current)
        for idx, skill in enumerate(candidate.skills):
            tax_entry = lookup_skill_in_taxonomy(skill.name)

            # Resolve Complexity Level
            if tax_entry:
                complexity = tax_entry.complexity_level
            else:
                # Fallback complexity mapping
                prof_map = {"foundational": 1.0, "intermediate": 1.8, "advanced": 2.8, "expert": 4.0}
                complexity = prof_map.get(skill.proficiency.lower(), 1.5)

            # Resolve Recency (Estimated from experience duration or explicit date)
            # More recently listed skills or verified skills get lower delta_t
            years = skill.years_experience
            months_ago = max(1.0, (10.0 - min(8.0, years)) * 4.0)

            # Suppress gap penalty from recency offset
            adjusted_months_ago = max(1.0, months_ago - (suppressed_gap_months * 0.5))

            recency_weight = self.compute_recency_weight(
                months_ago=adjusted_months_ago,
                half_life_months=profile.decay_half_life_months,
                decay_alpha=profile.recency_decay_alpha
            )

            # Verification weight
            w_i = 1.25 if skill.verified else 1.0

            # Compute skill contribution: w_i * RecencyWeight(t_i) * ComplexityLevel(s_i)
            skill_contribution = w_i * recency_weight * complexity
            total_velocity_sum += skill_contribution

            if adjusted_months_ago <= 18.0:
                recent_acquisitions_count += 1

        # Apply active learning acceleration multiplier if candidate shows continuous recent learning
        acceleration_factor = 1.0
        if recent_acquisitions_count >= 2:
            acceleration_factor = 1.0 + min(0.40, (recent_acquisitions_count * 0.08) * (profile.acceleration_multiplier - 1.0) * 3.0)

        # Normalize score into intuitive scale (0 - 100)
        raw_velocity = total_velocity_sum * acceleration_factor
        normalized_velocity = min(100.0, (raw_velocity / max(1.0, 4.5 + total_skills * 0.8)) * 50.0 + 35.0)
        normalized_velocity = round(normalized_velocity, 2)

        # Trajectory percentile estimate
        percentile = min(99.0, max(1.0, normalized_velocity * 0.98))

        rationale = (
            f"Demonstrated steady skill expansion across {total_skills} competencies "
            f"with {recent_acquisitions_count} recent additions. "
            f"{suppressed_gap_months} months of career gap penalties safely suppressed under '{profile.domain_name}' profile."
        )

        return SkillVelocityResult(
            candidate_id=candidate.candidate_id,
            velocity_score=normalized_velocity,
            trajectory_percentile=round(percentile, 1),
            gap_count=len(candidate.career_gaps),
            suppressed_gap_months=suppressed_gap_months,
            active_learning_acceleration=round(acceleration_factor, 3),
            velocity_rationale=rationale
        )
