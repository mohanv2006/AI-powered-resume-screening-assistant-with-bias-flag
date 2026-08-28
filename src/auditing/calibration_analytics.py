"""Recruiter Calibration Analytics & Longitudinal Drift Engine.

Aggregates behavioral override statistics across all hiring managers,
tracks longitudinal DOR drift, and assigns automated debiasing calibration modules.
"""

from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import numpy as np
from src.core.schemas import DisparateOverrideMetric
from src.auditing.override_monitor import DisparateOverrideMonitor


class RecruiterCalibrationAnalytics:
    """Longitudinal calibration analytics dashboard and debiasing assignment engine."""

    def __init__(self, override_monitor: Optional[DisparateOverrideMonitor] = None):
        self.monitor = override_monitor or DisparateOverrideMonitor()

    def get_recruiter_leaderboard(self) -> List[DisparateOverrideMetric]:
        """Calculates calibration metrics for all recruiters present in audit logs."""
        recruiter_ids = sorted(list({log.recruiter_id for log in self.monitor.decision_logs}))
        metrics = [self.monitor.calculate_recruiter_dor(rid) for rid in recruiter_ids]
        # Sort by risk severity (highest DOR first)
        metrics.sort(key=lambda m: m.disparate_override_ratio, reverse=True)
        return metrics

    def get_organization_summary(self) -> Dict[str, Any]:
        """Computes org-wide longitudinal metrics and bias calibration status."""
        leaderboard = self.get_recruiter_leaderboard()
        total_reviews = sum(m.total_reviews for m in leaderboard)
        total_overrides = sum(m.total_overrides for m in leaderboard)

        mean_dor = float(np.mean([m.disparate_override_ratio for m in leaderboard])) if leaderboard else 1.0
        flagged_count = sum(1 for m in leaderboard if m.risk_level in ["HIGH_RISK", "CRITICAL_ALERT"])

        training_modules = {
            "CRITICAL_ALERT": "Module 401: Cognitive Mitigation & Mandatory Standardized Rubric Compliance",
            "HIGH_RISK": "Module 201: Algorithmic Recommendation Alignment & Implicit Bias Reduction",
            "MONITORING": "Module 101: Refresher on Structured Non-Discriminatory Evaluation"
        }

        action_plan = []
        for m in leaderboard:
            if m.risk_level in training_modules:
                action_plan.append({
                    "recruiter_id": m.recruiter_id,
                    "risk_level": m.risk_level,
                    "dor": m.disparate_override_ratio,
                    "assigned_module": training_modules[m.risk_level]
                })

        return {
            "total_screenings_logged": total_reviews,
            "total_overrides_logged": total_overrides,
            "mean_organization_dor": round(mean_dor, 3),
            "flagged_recruiters_count": flagged_count,
            "active_recruiters_monitored": len(leaderboard),
            "remediation_action_plan": action_plan
        }
