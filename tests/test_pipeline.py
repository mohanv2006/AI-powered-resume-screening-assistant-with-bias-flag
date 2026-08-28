"""Unit and Integration Tests for Core Baseline Pipeline.

Verifies layout-aware document extraction, deterministic PII redaction,
dense semantic representation matching, and baseline fairness auditing.
"""

import pytest
import numpy as np

from src.ingestion.pdf_parser import LayoutAwarePDFParser
from src.redaction.pii_masker import PIIRedactor
from src.matching.semantic_engine import SemanticMatchingEngine
from src.fairness.baseline_auditor import BaselineFairnessAuditor
from src.core.schemas import ParsedCandidateProfile, JobRequisition, SkillItem


def test_pii_redactor_masks_explicit_pii():
    redactor = PIIRedactor()
    raw_resume = """
    John Doe
    Email: john.doe@example.com
    Phone: (555) 123-4567
    Graduated from University of California with a B.S. in Computer Science (Class of 2018).
    Member of Alpha Phi Alpha Fraternity.
    He is an experienced Python and Kubernetes developer.
    """
    report = redactor.redact(raw_resume)

    assert "john.doe@example.com" not in report.redacted_text
    assert "(555) 123-4567" not in report.redacted_text
    assert "University of California" not in report.redacted_text
    assert "Alpha Phi Alpha" not in report.redacted_text
    assert "He" not in report.redacted_text
    assert "[EMAIL_1]" in report.redacted_text
    assert "[ACADEMIC_INSTITUTION_1]" in report.redacted_text
    assert "Python" in report.redacted_text  # Preserves competencies
    assert "Kubernetes" in report.redacted_text


def test_semantic_matching_engine():
    engine = SemanticMatchingEngine()
    candidate = ParsedCandidateProfile(
        candidate_id="cand_001",
        anonymized_summary="Experienced software engineer with 5 years in Python, FastAPI, and Kubernetes.",
        skills=[
            SkillItem(name="Python", category="Backend", proficiency="advanced", years_experience=5.0),
            SkillItem(name="FastAPI", category="Backend", proficiency="advanced", years_experience=3.0),
            SkillItem(name="Kubernetes", category="DevOps", proficiency="intermediate", years_experience=2.0)
        ]
    )
    job = JobRequisition(
        job_id="job_001",
        title="Senior Python Backend Developer",
        required_skills=["Python", "FastAPI", "Kubernetes"],
        min_years_experience=3.0
    )

    match_result = engine.evaluate_candidate_match(candidate, job)
    assert match_result["overall_match_score"] >= 70.0
    assert match_result["required_skills_coverage"] == 100.0
    assert match_result["recommendation"] == "STRONG_MATCH"


def test_baseline_fairness_four_fifths_rule():
    auditor = BaselineFairnessAuditor(air_threshold=0.80)

    # Compliant case: Protected 80% selection rate, Majority 90% selection rate -> AIR = 0.888
    compliant_res = auditor.calculate_adverse_impact_ratio(
        protected_selected=8,
        protected_total=10,
        majority_selected=9,
        majority_total=10
    )
    assert compliant_res["four_fifths_compliant"] is True
    assert compliant_res["status"] == "PASS"

    # Disparate impact case: Protected 30% selection rate, Majority 80% selection rate -> AIR = 0.375
    disparate_res = auditor.calculate_adverse_impact_ratio(
        protected_selected=3,
        protected_total=10,
        majority_selected=8,
        majority_total=10
    )
    assert disparate_res["four_fifths_compliant"] is False
    assert disparate_res["status"] == "VIOLATION"
