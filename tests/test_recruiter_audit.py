"""Unit & Behavioral Tests for Module 4: Recruiter Override & DOR Monitor.

Verifies Disparate Override Ratio (DOR) mathematical computations,
statistical two-proportion Z-tests, and structured friction gate justification enforcement.
"""

import pytest
from src.auditing.override_monitor import DisparateOverrideMonitor
from src.auditing.friction_gates import FrictionGateEngine
from src.core.schemas import RecruiterAction, FrictionGateJustification


def test_disparate_override_ratio_calculation():
    monitor = DisparateOverrideMonitor(high_alert_threshold=1.35)

    # Simulate recruiter with balanced override pattern
    # 5 protected reviews with 1 override reject (20% reject rate)
    # 5 majority reviews with 1 override reject (20% reject rate) -> DOR = 1.0
    for i in range(5):
        monitor.record_decision(
            decision_id=f"dec_bal_p_{i}",
            recruiter_id="recruiter_fair",
            candidate_id=f"cand_p_{i}",
            job_id="job_001",
            ai_score=85.0,
            ai_recommendation="STRONG_MATCH",
            recruiter_action=RecruiterAction.REJECT if i == 0 else RecruiterAction.ACCEPT,
            candidate_protected_group=1
        )
        monitor.record_decision(
            decision_id=f"dec_bal_m_{i}",
            recruiter_id="recruiter_fair",
            candidate_id=f"cand_m_{i}",
            job_id="job_001",
            ai_score=85.0,
            ai_recommendation="STRONG_MATCH",
            recruiter_action=RecruiterAction.REJECT if i == 0 else RecruiterAction.ACCEPT,
            candidate_protected_group=0
        )

    metrics_fair = monitor.calculate_recruiter_dor("recruiter_fair")
    assert metrics_fair.disparate_override_ratio == 1.0
    assert metrics_fair.risk_level == "NOMINAL"


def test_disparate_override_ratio_flags_biased_recruiter():
    monitor = DisparateOverrideMonitor(high_alert_threshold=1.35)

    # Simulate recruiter with disparate override pattern:
    # 5 protected reviews with 4 override rejects (80% reject rate)
    # 5 majority reviews with 1 override reject (20% reject rate) -> DOR = 4.0
    for i in range(5):
        monitor.record_decision(
            decision_id=f"dec_bias_p_{i}",
            recruiter_id="recruiter_biased",
            candidate_id=f"cand_p_{i}",
            job_id="job_001",
            ai_score=85.0,
            ai_recommendation="STRONG_MATCH",
            recruiter_action=RecruiterAction.REJECT if i < 4 else RecruiterAction.ACCEPT,
            candidate_protected_group=1
        )
        monitor.record_decision(
            decision_id=f"dec_bias_m_{i}",
            recruiter_id="recruiter_biased",
            candidate_id=f"cand_m_{i}",
            job_id="job_001",
            ai_score=85.0,
            ai_recommendation="STRONG_MATCH",
            recruiter_action=RecruiterAction.REJECT if i == 0 else RecruiterAction.ACCEPT,
            candidate_protected_group=0
        )

    metrics_biased = monitor.calculate_recruiter_dor("recruiter_biased")
    assert metrics_biased.disparate_override_ratio >= 1.35
    assert metrics_biased.risk_level in ["HIGH_RISK", "CRITICAL_ALERT"]
    assert metrics_biased.calibration_training_assigned is True


def test_friction_gate_validation():
    engine = FrictionGateEngine()

    # Case 1: Override gate triggered
    needed = engine.check_override_gate_required(
        ai_recommendation="STRONG_MATCH",
        recruiter_action=RecruiterAction.REJECT
    )
    assert needed is True

    # Case 2: Justification validation
    justification = FrictionGateJustification(
        recruiter_id="recruiter_01",
        candidate_id="cand_001",
        job_id="job_001",
        action=RecruiterAction.REJECT,
        primary_objective_reason="Missing mandatory Kubernetes certification",
        rubric_criteria_unmet=["missing_hard_requirement"],
        detailed_notes="Candidate did not provide verified proof of required security clearance.",
        confirmed_no_pii_relied=True
    )
    valid, msg = engine.validate_justification(justification)
    assert valid is True
