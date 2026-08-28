"""Resume Ingestion, Redaction, Scoring & Explainability API Endpoints.

Provides endpoints for uploading raw PDF/text resumes, performing layout parsing,
security sanitization, PII redaction, dense semantic matching, and SHAP scorecard creation.
"""

from typing import Dict, List, Optional, Any
from fastapi import APIRouter, File, Form, UploadFile, HTTPException, Depends
from pydantic import BaseModel

from src.core.schemas import (
    ParsedCandidateProfile,
    CandidateEvaluationScorecard,
    JobRequisition,
    SecurityScanReport
)
from src.security.schema_isolation import IsolatedSchemaExtractor
from src.matching.semantic_engine import SemanticMatchingEngine
from src.trajectory.velocity_engine import SkillVelocityEngine
from src.fairness.explainability import ExplainabilityScorecardEngine
from src.debiasing.middleware import DebiasingMiddleware

router = APIRouter(prefix="/resumes", tags=["Resume Screening & Evaluation"])

# Global Service Singletons
schema_extractor = IsolatedSchemaExtractor()
semantic_engine = SemanticMatchingEngine()
velocity_engine = SkillVelocityEngine()
explainability_engine = ExplainabilityScorecardEngine()
debiasing_middleware = DebiasingMiddleware()


class ResumeScreeningResponse(BaseModel):
    candidate_profile: ParsedCandidateProfile
    security_report: SecurityScanReport
    evaluation_scorecard: CandidateEvaluationScorecard
    debiasing_strategy: str


@router.post("/screen", response_model=ResumeScreeningResponse)
async def screen_resume(
    file: UploadFile = File(...),
    job_id: str = Form("job_req_001"),
    job_title: str = Form("Senior Backend Engineer"),
    job_domain: str = Form("fast_paced_tech"),
    required_skills: str = Form("Python, Kubernetes, FastAPI, PostgreSQL"),
    min_years_experience: float = Form(3.0),
    debiasing_strategy: str = Form("hybrid")
):
    """Processes an uploaded resume through security sanitization, PII masking,

    velocity calculation, dense debiased matching, and SHAP scorecard synthesis.
    """
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty resume file uploaded.")

    # 1. Process & Isolate through Zero-Privilege Security Pipeline
    candidate_id = f"CAND_{file.filename.split('.')[0][:10]}"
    candidate_profile, security_report = schema_extractor.process_and_isolate(
        raw_content=file_bytes,
        filename=file.filename,
        candidate_id=candidate_id
    )

    # 2. Construct Job Requisition
    req_skills_list = [s.strip() for s in required_skills.split(",") if s.strip()]
    job = JobRequisition(
        job_id=job_id,
        title=job_title,
        domain=job_domain,
        required_skills=req_skills_list,
        min_years_experience=min_years_experience
    )

    # 3. Dense Representation & Latent Debiasing
    raw_emb = semantic_engine.encode([candidate_profile.anonymized_summary])[0]
    debiased_emb, debias_info = debiasing_middleware.process_embedding(
        raw_emb,
        strategy=debiasing_strategy,
        candidate_id=candidate_id
    )

    # 4. Semantic Match Scoring
    match_breakdown = semantic_engine.evaluate_candidate_match(
        candidate=candidate_profile,
        job=job,
        debiased_embedding=debiased_emb
    )

    # 5. Career Trajectory & Skill Acquisition Velocity
    velocity_res = velocity_engine.calculate_skill_velocity(
        candidate=candidate_profile,
        role_domain=job.domain
    )

    # 6. SHAP Feature Attributions & Scorecard Creation
    scorecard = explainability_engine.build_scorecard(
        candidate=candidate_profile,
        job=job,
        match_breakdown=match_breakdown,
        velocity_score=velocity_res.velocity_score,
        trajectory_score=82.0,
        debiasing_method=debiasing_strategy
    )

    return ResumeScreeningResponse(
        candidate_profile=candidate_profile,
        security_report=security_report,
        evaluation_scorecard=scorecard,
        debiasing_strategy=debiasing_strategy
    )
