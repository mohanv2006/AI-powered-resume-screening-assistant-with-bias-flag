"""Longitudinal Recruiter Behavioral Audit & Disparate Override Monitor.

Tracks human recruiter override patterns against AI recommendations,
calculating real-time Disparate Override Ratios (DOR) to detect downstream cognitive bias:
    DOR_r = P(Override Reject | Flagged Group) / P(Override Reject | Majority Group)
"""

import math
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from dataclasses import dataclass, field
import numpy as np
from scipy import stats

from src.core.schemas import (
    RecruiterAction,
    DisparateOverrideMetric,
    FrictionGateJustification
)


@dataclass
class RecruiterDecisionLog:
    decision_id: str
    recruiter_id: str
    candidate_id: str
    job_id: str
    ai_score: float
    ai_recommendation: str  # STRONG_MATCH, CONSIDER, REVIEW, UNQUALIFIED
    recruiter_action: RecruiterAction
    candidate_protected_group: int  # 1 = protected / flagged group, 0 = majority group
    timestamp: datetime = field(default_factory=datetime.utcnow)
    is_override: bool = False
    is_override_reject: bool = False  # Overrode an AI-shortlisted candidate to REJECT
    justification: Optional[FrictionGateJustification] = None


class DisparateOverrideMonitor:
    """Longitudinal audit monitor for recruiter overrides and downstream bias detection."""

    def __init__(self, high_alert_threshold: float = 1.35, low_alert_threshold: float = 0.75):
        self.high_alert_threshold = high_alert_threshold
        self.low_alert_threshold = low_alert_threshold
        self.decision_logs: List[RecruiterDecisionLog] = []

    def record_decision(
        self,
        decision_id: str,
        recruiter_id: str,
        candidate_id: str,
        job_id: str,
        ai_score: float,
        ai_recommendation: str,
        recruiter_action: RecruiterAction,
        candidate_protected_group: int,
        justification: Optional[FrictionGateJustification] = None
    ) -> RecruiterDecisionLog:
        """Logs a recruiter screening action and tracks whether it constituted an override."""
        ai_shortlisted = (ai_recommendation in ["STRONG_MATCH", "CONSIDER"])
        is_override = False
        is_override_reject = False

        if recruiter_action == RecruiterAction.OVERRIDE_REJECT or (ai_shortlisted and recruiter_action == RecruiterAction.REJECT):
            is_override = True
            is_override_reject = True
        elif recruiter_action == RecruiterAction.OVERRIDE_ACCEPT or (not ai_shortlisted and recruiter_action == RecruiterAction.ACCEPT):
            is_override = True

        log_entry = RecruiterDecisionLog(
            decision_id=decision_id,
            recruiter_id=recruiter_id,
            candidate_id=candidate_id,
            job_id=job_id,
            ai_score=ai_score,
            ai_recommendation=ai_recommendation,
            recruiter_action=recruiter_action,
            candidate_protected_group=candidate_protected_group,
            is_override=is_override,
            is_override_reject=is_override_reject,
            justification=justification
        )
        self.decision_logs.append(log_entry)
        return log_entry

    def calculate_recruiter_dor(self, recruiter_id: str) -> DisparateOverrideMetric:
        """Calculates Disparate Override Ratio (DOR_r) and statistical significance for a specific recruiter."""
        recruiter_entries = [log for log in self.decision_logs if log.recruiter_id == recruiter_id]

        if not recruiter_entries:
            return DisparateOverrideMetric(
                recruiter_id=recruiter_id,
                sample_period_start=datetime.utcnow().strftime("%Y-%m-%d"),
                sample_period_end=datetime.utcnow().strftime("%Y-%m-%d"),
                total_reviews=0,
                total_overrides=0,
                disparate_override_ratio=1.0,
                adverse_impact_ratio=1.0,
                z_score_disparity=0.0,
                risk_level="NOMINAL"
            )

        # Candidates who were AI-shortlisted
        shortlisted = [log for log in recruiter_entries if log.ai_recommendation in ["STRONG_MATCH", "CONSIDER"]]

        prot_shortlisted = [log for log in shortlisted if log.candidate_protected_group == 1]
        maj_shortlisted = [log for log in shortlisted if log.candidate_protected_group == 0]

        n_prot = len(prot_shortlisted)
        n_maj = len(maj_shortlisted)

        prot_override_rejects = sum(1 for log in prot_shortlisted if log.is_override_reject)
        maj_override_rejects = sum(1 for log in maj_shortlisted if log.is_override_reject)

        # Probabilities
        p_prot_rej = (prot_override_rejects / n_prot) if n_prot > 0 else 0.0
        p_maj_rej = (maj_override_rejects / n_maj) if n_maj > 0 else 0.0

        # DOR calculation
        if p_maj_rej == 0.0:
            dor = 1.0 if p_prot_rej == 0.0 else (p_prot_rej * 2.0 + 1.0)
        else:
            dor = p_prot_rej / p_maj_rej

        # Adverse Impact Ratio in selection
        prot_accepts = sum(1 for log in recruiter_entries if log.candidate_protected_group == 1 and log.recruiter_action in [RecruiterAction.ACCEPT, RecruiterAction.OVERRIDE_ACCEPT])
        maj_accepts = sum(1 for log in recruiter_entries if log.candidate_protected_group == 0 and log.recruiter_action in [RecruiterAction.ACCEPT, RecruiterAction.OVERRIDE_ACCEPT])
        total_prot = sum(1 for log in recruiter_entries if log.candidate_protected_group == 1)
        total_maj = sum(1 for log in recruiter_entries if log.candidate_protected_group == 0)

        prot_sel_rate = (prot_accepts / total_prot) if total_prot > 0 else 1.0
        maj_sel_rate = (maj_accepts / total_maj) if total_maj > 0 else 1.0
        air = (prot_sel_rate / maj_sel_rate) if maj_sel_rate > 0 else 1.0

        # Two-proportion Z-test for override disparity
        total_shortlisted = n_prot + n_maj
        total_rej = prot_override_rejects + maj_override_rejects
        p_pool = (total_rej / total_shortlisted) if total_shortlisted > 0 else 0.0

        if n_prot > 0 and n_maj > 0 and 0 < p_pool < 1:
            se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_prot + 1.0 / n_maj))
            z_score = (p_prot_rej - p_maj_rej) / max(1e-7, se)
        else:
            z_score = 0.0

        # Determine Risk Level
        risk_level = "NOMINAL"
        assign_training = False
        if dor >= self.high_alert_threshold and len(recruiter_entries) >= 5:
            if z_score >= 1.96 or dor >= 1.60:
                risk_level = "CRITICAL_ALERT"
                assign_training = True
            else:
                risk_level = "HIGH_RISK"
                assign_training = True
        elif dor > 1.15 and len(recruiter_entries) >= 5:
            risk_level = "MONITORING"

        return DisparateOverrideMetric(
            recruiter_id=recruiter_id,
            sample_period_start=min(log.timestamp for log in recruiter_entries).strftime("%Y-%m-%d"),
            sample_period_end=max(log.timestamp for log in recruiter_entries).strftime("%Y-%m-%d"),
            total_reviews=len(recruiter_entries),
            total_overrides=sum(1 for log in recruiter_entries if log.is_override),
            disparate_override_ratio=round(dor, 3),
            adverse_impact_ratio=round(air, 3),
            z_score_disparity=round(z_score, 3),
            risk_level=risk_level,
            calibration_training_assigned=assign_training
        )
