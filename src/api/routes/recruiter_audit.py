"""Module 4: Recruiter Confirmation Bias & Disparate Override Monitor API Endpoints.

Provides endpoints for logging recruiter screening actions, computing Disparate Override Ratios (DOR),
enforcing structured justification friction gates, and tracking calibration drift.
"""

from typing import Dict, List, Optional, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.core.schemas import (
    RecruiterAction,
    DisparateOverrideMetric,
    FrictionGateJustification
)
from src.auditing.override_monitor import DisparateOverrideMonitor
from src.auditing.friction_gates import FrictionGateEngine
from src.auditing.calibration_analytics import RecruiterCalibrationAnalytics

router = APIRouter(prefix="/recruiter-audit", tags=["Module 4: Recruiter DOR & Bias Monitor"])

# Shared singleton auditor
override_monitor = DisparateOverrideMonitor()
friction_engine = FrictionGateEngine()
calibration_analytics = RecruiterCalibrationAnalytics(override_monitor=override_monitor)

# Pre-populate sample benchmark logs to allow immediate calibration metrics viewing
for i in range(12):
    # Recruiter A: Balanced overrides
    override_monitor.record_decision(
        decision_id=f"dec_a_{i}",
        recruiter_id="recruiter_alpha",
        candidate_id=f"cand_a_{i}",
        job_id="job_001",
        ai_score=85.0,
        ai_recommendation="STRONG_MATCH",
        recruiter_action=RecruiterAction.ACCEPT if i % 4 != 0 else RecruiterAction.REJECT,
        candidate_protected_group=1 if i % 2 == 0 else 0
    )
    # Recruiter B: Disparate overrides (higher override rejects on protected group)
    override_monitor.record_decision(
        decision_id=f"dec_b_{i}",
        recruiter_id="recruiter_beta",
        candidate_id=f"cand_b_{i}",
        job_id="job_001",
        ai_score=88.0,
        ai_recommendation="STRONG_MATCH",
        recruiter_action=RecruiterAction.REJECT if (i % 2 == 0) else RecruiterAction.ACCEPT,
        candidate_protected_group=1 if (i % 2 == 0) else 0
    )


class LogDecisionRequest(BaseModel):
    decision_id: str = "dec_101"
    recruiter_id: str = "recruiter_01"
    candidate_id: str = "cand_001"
    job_id: str = "job_001"
    ai_score: float = 85.0
    ai_recommendation: str = "STRONG_MATCH"
    recruiter_action: RecruiterAction = RecruiterAction.ACCEPT
    candidate_protected_group: int = 0
    justification: Optional[FrictionGateJustification] = None


@router.post("/log-decision")
async def log_screening_decision(request: LogDecisionRequest):
    """Logs a recruiter screening action. If the recruiter attempts to reject an AI-shortlisted

    candidate, evaluates friction gate justification compliance.
    """
    # Check if friction gate is triggered
    gate_needed = friction_engine.check_override_gate_required(
        ai_recommendation=request.ai_recommendation,
        recruiter_action=request.recruiter_action
    )

    if gate_needed and request.justification is None:
        raise HTTPException(
            status_code=422,
            detail="Friction Gate Triggered: Overriding AI-shortlisted candidate requires structured rubric justification."
        )

    if request.justification:
        valid, msg = friction_engine.validate_justification(request.justification)
        if not valid:
            raise HTTPException(status_code=400, detail=f"Invalid Friction Gate Justification: {msg}")

    log_entry = override_monitor.record_decision(
        decision_id=request.decision_id,
        recruiter_id=request.recruiter_id,
        candidate_id=request.candidate_id,
        job_id=request.job_id,
        ai_score=request.ai_score,
        ai_recommendation=request.ai_recommendation,
        recruiter_action=request.recruiter_action,
        candidate_protected_group=request.candidate_protected_group,
        justification=request.justification
    )

    dor_metrics = override_monitor.calculate_recruiter_dor(request.recruiter_id)

    return {
        "status": "LOGGED",
        "decision_id": log_entry.decision_id,
        "is_override": log_entry.is_override,
        "friction_gate_passed": bool(request.justification is not None or not gate_needed),
        "updated_recruiter_dor": dor_metrics.disparate_override_ratio,
        "risk_level": dor_metrics.risk_level
    }


@router.get("/metrics/{recruiter_id}", response_model=DisparateOverrideMetric)
async def get_recruiter_metrics(recruiter_id: str):
    """Calculates real-time Disparate Override Ratio (DOR) and statistical disparity for a recruiter."""
    return override_monitor.calculate_recruiter_dor(recruiter_id)


@router.get("/organization-summary")
async def get_organization_calibration_summary():
    """Returns organizational longitudinal calibration metrics, leaderboard, and debiasing action plans."""
    return calibration_analytics.get_organization_summary()
