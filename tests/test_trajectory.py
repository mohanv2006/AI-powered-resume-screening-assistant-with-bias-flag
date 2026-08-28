"""Unit & Mathematical Rigor Tests for Module 2: Career Trajectory & Velocity.

Verifies Competency DAG traversal, Skill Acquisition Velocity Index computation,
and Contextual Career Gap categorization and penalty suppression.
"""

import pytest
from src.trajectory.skill_dag import CompetencyDAG
from src.trajectory.velocity_engine import SkillVelocityEngine
from src.trajectory.gap_categorizer import ContextualGapCategorizer
from src.core.schemas import ParsedCandidateProfile, SkillItem, CareerGapCategory


def test_competency_dag_prerequisites():
    dag = CompetencyDAG()
    depth_fastapi = dag.get_prerequisite_depth("fastapi")
    depth_k8s = dag.get_prerequisite_depth("kubernetes")

    assert depth_fastapi >= 2  # Depends on Python and REST API
    assert depth_k8s >= 2      # Depends on Docker

    progression = dag.evaluate_skill_progression(["python", "fastapi", "docker", "kubernetes", "pytorch"])
    assert len(progression["clusters_covered"]) >= 2
    assert progression["advanced_milestones"] >= 2


def test_skill_velocity_computation_and_gap_suppression():
    velocity_engine = SkillVelocityEngine()
    gap_categorizer = ContextualGapCategorizer()

    # Candidate with caregiving break
    gap = gap_categorizer.categorize_gap(
        start_date="2022-01",
        end_date="2022-09",
        duration_months=8,
        context_text="Parental leave for childcare and independent open-source contribution"
    )
    assert gap.detected_category in [CareerGapCategory.CAREGIVING_FAMILY, CareerGapCategory.OPENSOURCE_INDEPENDENT]
    assert gap.penalty_suppressed is True

    candidate = ParsedCandidateProfile(
        candidate_id="cand_traj_001",
        skills=[
            SkillItem(name="Python", category="Backend", proficiency="advanced", years_experience=4.0, verified=True),
            SkillItem(name="FastAPI", category="Backend", proficiency="advanced", years_experience=2.0, verified=True),
            SkillItem(name="Kubernetes", category="DevOps", proficiency="intermediate", years_experience=1.5, verified=True),
            SkillItem(name="PyTorch", category="AI", proficiency="intermediate", years_experience=1.0, verified=True)
        ],
        career_gaps=[gap]
    )

    velocity_result = velocity_engine.calculate_skill_velocity(candidate, role_domain="fast_paced_tech")
    assert velocity_result.velocity_score >= 70.0
    assert velocity_result.suppressed_gap_months == 8
    assert velocity_result.active_learning_acceleration >= 1.0
