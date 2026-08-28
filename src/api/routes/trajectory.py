"""Module 2: Career Trajectory & Skill-Velocity API Endpoints.

Provides endpoints for computing Skill Acquisition Velocity Indices,
traversing Competency DAGs, classifying career gaps, and calibrating role sensitivities.
"""

from typing import Dict, List, Optional, Any
from fastapi import APIRouter
from pydantic import BaseModel, Field

from src.core.schemas import (
    SkillVelocityResult,
    CareerGap,
    ParsedCandidateProfile,
    SkillItem
)
from src.trajectory.velocity_engine import SkillVelocityEngine
from src.trajectory.gap_categorizer import ContextualGapCategorizer
from src.trajectory.skill_dag import CompetencyDAG
from src.trajectory.sensitivity_config import SensitivityMatrixManager

router = APIRouter(prefix="/trajectory", tags=["Module 2: Skill-Velocity & Trajectory"])

velocity_engine = SkillVelocityEngine()
gap_categorizer = ContextualGapCategorizer()
dag_engine = CompetencyDAG()
sensitivity_mgr = SensitivityMatrixManager()


class VelocityCalcRequest(BaseModel):
    candidate_id: str = "cand_001"
    skills: List[str] = Field(default_factory=lambda: ["Python", "Kubernetes", "FastAPI", "Docker"])
    role_domain: str = "fast_paced_tech"
    gap_months_suppressed: int = 0


class GapClassifyRequest(BaseModel):
    gap_duration_months: int = 8
    context_text: str = "Took parental leave to care for newborn child while maintaining open source libraries"
    role_domain: str = "fast_paced_tech"


@router.post("/velocity-calculate", response_model=SkillVelocityResult)
async def calculate_velocity(request: VelocityCalcRequest):
    """Calculates non-linear Skill Acquisition Velocity Index:

    V_skill = sum_{i in Skills} w_i * RecencyWeight(t_i) * ComplexityLevel(s_i)
    """
    skill_items = [
        SkillItem(
            name=s,
            category="General",
            proficiency="advanced" if i < 2 else "intermediate",
            years_experience=2.0 + i,
            verified=True
        )
        for i, s in enumerate(request.skills)
    ]

    gaps = []
    if request.gap_months_suppressed > 0:
        gaps.append(
            gap_categorizer.categorize_gap(
                start_date="2022-01",
                end_date="2022-08",
                duration_months=request.gap_months_suppressed,
                context_text="Caregiving & Open Source Contribution"
            )
        )

    profile = ParsedCandidateProfile(
        candidate_id=request.candidate_id,
        skills=skill_items,
        career_gaps=gaps
    )

    result = velocity_engine.calculate_skill_velocity(
        candidate=profile,
        role_domain=request.role_domain
    )
    return result


@router.post("/gap-classify", response_model=CareerGap)
async def classify_gap(request: GapClassifyRequest):
    """Classifies career breaks into contextual buckets (Caregiving, Upskilling,

    OpenSource, etc.) and suppresses negative time-decay penalties.
    """
    return gap_categorizer.categorize_gap(
        start_date="2023-01",
        end_date="2023-09",
        duration_months=request.gap_duration_months,
        context_text=request.context_text,
        role_domain=request.role_domain
    )


@router.get("/sensitivity-matrix")
async def get_sensitivity_matrix():
    """Returns the administrative role sensitivity calibration matrix."""
    return {
        "profiles": {
            k: v.model_dump() for k, v in sensitivity_mgr.profiles.items()
        },
        "default_role_profile": sensitivity_mgr.default_role
    }
