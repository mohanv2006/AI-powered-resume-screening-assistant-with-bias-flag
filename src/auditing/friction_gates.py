"""Staged Unmasking & Structured Friction Gate Enforcement Engine.

Preserves demographic masking until interview milestones and triggers mandatory
structured objective justifications when recruiters attempt to override AI recommendations.
"""

from typing import Dict, List, Optional, Tuple, Any
from src.core.schemas import (
    FrictionGateStatus,
    FrictionGateJustification,
    RecruiterAction,
    CandidateEvaluationScorecard
)


class FrictionGateEngine:
    """Controls staged demographic unmasking and enforces objective justification friction gates."""

    def __init__(self, enable_friction_gates: bool = True):
        self.enable_friction_gates = enable_friction_gates
        self.valid_rubric_criteria = {
            "missing_hard_requirement",
            "unverified_credentials",
            "domain_experience_mismatch",
            "communication_clarity",
            "portfolio_evidence_lacking",
            "salary_range_incompatible",
            "work_authorization_mismatch"
        }

    def check_override_gate_required(
        self,
        ai_recommendation: str,
        recruiter_action: RecruiterAction
    ) -> bool:
        """Determines if the recruiter's action constitutes an override requiring a friction gate."""
        if not self.enable_friction_gates:
            return False

        ai_is_positive = (ai_recommendation in ["STRONG_MATCH", "CONSIDER"])
        recruiter_rejects = (recruiter_action in [RecruiterAction.REJECT, RecruiterAction.OVERRIDE_REJECT])

        # Overriding a positive AI recommendation with a rejection requires friction justification
        return bool(ai_is_positive and recruiter_rejects)

    def validate_justification(
        self,
        justification: FrictionGateJustification
    ) -> Tuple[bool, str]:
        """Validates that recruiter justification meets objective non-discriminatory standards."""
        if len(justification.detailed_notes.strip()) < 15:
            return False, "Justification notes must contain at least 15 characters of objective rationale."

        if not justification.rubric_criteria_unmet:
            return False, "At least one objective rubric criterion must be explicitly selected."

        if not justification.confirmed_no_pii_relied:
            return False, "Must explicitly certify that no demographic or non-job-related factors influenced this decision."

        return True, "Friction gate justification validated successfully."

    def unmask_candidate_for_milestone(
        self,
        scorecard: CandidateEvaluationScorecard,
        masked_profile: Dict[str, Any],
        unmasking_authorized: bool = False
    ) -> Dict[str, Any]:
        """Controls staged unmasking.

        Demographics remain masked until stage milestone (e.g. interview scheduled).
        """
        if not unmasking_authorized:
            return {
                "candidate_id": scorecard.candidate_id,
                "unmasked": False,
                "status": "Demographic tokens masked for bias prevention.",
                "viewable_profile": masked_profile
            }

        return {
            "candidate_id": scorecard.candidate_id,
            "unmasked": True,
            "status": "Demographic tokens unmasked for scheduled interview milestone.",
            "viewable_profile": masked_profile
        }
