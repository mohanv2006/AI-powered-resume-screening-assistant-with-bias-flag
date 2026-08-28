"""Baseline Algorithmic Fairness & Disparate Impact Auditor.

Evaluates candidate pool selection metrics using the EEOC Four-Fifths (80%) Rule,
Adverse Impact Ratio (AIR), Demographic Parity, and Equal Opportunity Difference.
"""

from typing import Dict, List, Any, Optional
import numpy as np


class BaselineFairnessAuditor:
    """Production fairness auditor evaluating demographic parity and disparate impact ratios."""

    def __init__(self, air_threshold: float = 0.80):
        self.air_threshold = air_threshold

    def calculate_adverse_impact_ratio(
        self,
        protected_selected: int,
        protected_total: int,
        majority_selected: int,
        majority_total: int
    ) -> Dict[str, Any]:
        """Calculates Adverse Impact Ratio (AIR) according to the Uniform Guidelines on

        Employee Selection Procedures (UGESP):
        AIR = (Protected Selection Rate) / (Majority Selection Rate)
        """
        if protected_total == 0 or majority_total == 0:
            return {
                "air": 1.0,
                "four_fifths_compliant": True,
                "protected_selection_rate": 0.0,
                "majority_selection_rate": 0.0,
                "status": "INSUFFICIENT_DATA"
            }

        rate_protected = protected_selected / protected_total
        rate_majority = majority_selected / majority_total

        if rate_majority == 0:
            air = 1.0 if rate_protected == 0 else 2.0
        else:
            air = rate_protected / rate_majority

        is_compliant = air >= self.air_threshold

        # Chi-squared test for statistical significance of disparity
        total_n = protected_total + majority_total
        total_selected = protected_selected + majority_selected
        total_rejected = total_n - total_selected

        p_val = 1.0
        if total_n > 0 and total_selected > 0 and total_rejected > 0:
            exp_prot_sel = (protected_total * total_selected) / total_n
            exp_prot_rej = (protected_total * total_rejected) / total_n
            exp_maj_sel = (majority_total * total_selected) / total_n
            exp_maj_rej = (majority_total * total_rejected) / total_n

            chi2 = (
                ((protected_selected - exp_prot_sel) ** 2) / max(0.1, exp_prot_sel) +
                (((protected_total - protected_selected) - exp_prot_rej) ** 2) / max(0.1, exp_prot_rej) +
                ((majority_selected - exp_maj_sel) ** 2) / max(0.1, exp_maj_sel) +
                (((majority_total - majority_selected) - exp_maj_rej) ** 2) / max(0.1, exp_maj_rej)
            )
            # 1 degree of freedom approximate p-value (chi-square survival)
            p_val = float(np.exp(-0.5 * chi2)) if chi2 > 0 else 1.0

        return {
            "air": round(air, 4),
            "four_fifths_compliant": bool(is_compliant),
            "protected_selection_rate": round(rate_protected, 4),
            "majority_selection_rate": round(rate_majority, 4),
            "chi2_p_value": round(p_val, 4),
            "disparity_statistically_significant": bool(p_val < 0.05 and not is_compliant),
            "status": "PASS" if is_compliant else "VIOLATION"
        }

    def audit_candidate_pool(
        self,
        candidate_scores: List[float],
        group_assignments: List[int],  # 1 = protected group, 0 = majority group
        selection_threshold: float = 70.0
    ) -> Dict[str, Any]:
        """Audits an entire screened candidate pool for demographic parity and selection rate balance."""
        scores = np.array(candidate_scores)
        groups = np.array(group_assignments)

        protected_mask = (groups == 1)
        majority_mask = (groups == 0)

        prot_total = int(np.sum(protected_mask))
        maj_total = int(np.sum(majority_mask))

        prot_sel = int(np.sum(scores[protected_mask] >= selection_threshold)) if prot_total > 0 else 0
        maj_sel = int(np.sum(scores[majority_mask] >= selection_threshold)) if maj_total > 0 else 0

        air_report = self.calculate_adverse_impact_ratio(
            protected_selected=prot_sel,
            protected_total=prot_total,
            majority_selected=maj_sel,
            majority_total=maj_total
        )

        mean_prot_score = float(np.mean(scores[protected_mask])) if prot_total > 0 else 0.0
        mean_maj_score = float(np.mean(scores[majority_mask])) if maj_total > 0 else 0.0

        return {
            "air_analysis": air_report,
            "mean_protected_score": round(mean_prot_score, 2),
            "mean_majority_score": round(mean_maj_score, 2),
            "score_gap": round(mean_maj_score - mean_prot_score, 2),
            "total_candidates": len(candidate_scores),
            "protected_count": prot_total,
            "majority_count": maj_total
        }
