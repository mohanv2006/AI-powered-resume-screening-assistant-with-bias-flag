"""Deterministic Pydantic v2 Schemas for AI Resume Screening System.

Enforces rigid structural isolation, strict typing, deterministic validation,
and compliance tracking across all 5 enterprise modules.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from datetime import date, datetime
from pydantic import BaseModel, Field, ConfigDict


# ==========================================
# 1. Enums & Categorical Types
# ==========================================

class ProtectedAttribute(str, Enum):
    GENDER = "gender"
    RACE = "race"
    AGE = "age"
    DISABILITY = "disability"
    VETERAN_STATUS = "veteran_status"


class CareerGapCategory(str, Enum):
    UPSKILLING_EDUCATION = "Upskilling_Education"
    CAREGIVING_FAMILY = "Caregiving_Family"
    OPENSOURCE_INDEPENDENT = "OpenSource_Independent"
    MEDICAL_HEALTH = "Medical_Health"
    MILITARY_CIVIC = "Military_Civic"
    CAREER_TRANSITION = "Career_Transition"
    UNSPECIFIED = "Unspecified"


class SecurityThreatLevel(str, Enum):
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class VoiceVerbosityTier(str, Enum):
    SUMMARY = "summary"
    DETAILED_METRICS = "detailed_metrics"
    FAIRNESS_AUDIT = "fairness_audit"


class RecruiterAction(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"
    OVERRIDE_ACCEPT = "override_accept"
    OVERRIDE_REJECT = "override_reject"


class FrictionGateStatus(str, Enum):
    PASSED = "passed"
    TRIGGERED = "triggered"
    BYPASSED = "bypassed"


# ==========================================
# 2. Ingestion, Redaction & Candidate Models
# ==========================================

class SkillItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., description="Canonical name of the skill")
    category: str = Field("General", description="Category or taxonomy domain")
    proficiency: str = Field("intermediate", description="Proficiency: foundational, intermediate, advanced, expert")
    first_acquired_date: Optional[str] = Field(None, description="ISO date YYYY-MM or year when first used")
    last_used_date: Optional[str] = Field(None, description="ISO date YYYY-MM or year when last used")
    years_experience: float = Field(1.0, ge=0.0, description="Estimated years of hands-on experience")
    verified: bool = Field(False, description="Whether skill is evidenced by project or credential")


class WorkExperience(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role_title: str = Field(..., description="Job title / role")
    company_masked: str = Field(..., description="Anonymized company identifier e.g. [COMPANY_A]")
    start_date: str = Field(..., description="Start date YYYY-MM or YYYY")
    end_date: Optional[str] = Field(None, description="End date YYYY-MM, YYYY or 'Present'")
    duration_months: int = Field(..., ge=0, description="Duration in months")
    responsibilities: List[str] = Field(default_factory=list, description="Key sanitized bullet points")
    skills_demonstrated: List[str] = Field(default_factory=list, description="Extracted skills utilized")


class EducationEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    degree: str = Field(..., description="Degree type e.g. Bachelor of Science, Master")
    field_of_study: str = Field(..., description="Major or specialization e.g. Computer Science")
    institution_masked: str = Field(..., description="Anonymized university identifier e.g. [UNIVERSITY_1]")
    graduation_year: Optional[int] = Field(None, description="Graduation year if provided")


class CareerGap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_date: str = Field(..., description="Start date of career break")
    end_date: str = Field(..., description="End date of career break")
    duration_months: int = Field(..., ge=0, description="Gap length in months")
    detected_category: CareerGapCategory = Field(CareerGapCategory.UNSPECIFIED)
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    context_notes: str = Field("", description="Extracted justification (e.g., full-time open-source, family care)")
    penalty_suppressed: bool = Field(True, description="Whether time-decay penalty is suppressed for this gap")


class ParsedCandidateProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str = Field(..., description="Unique anonymized candidate identifier")
    anonymized_summary: str = Field("", description="Masked executive summary")
    skills: List[SkillItem] = Field(default_factory=list)
    experiences: List[WorkExperience] = Field(default_factory=list)
    education: List[EducationEntry] = Field(default_factory=list)
    career_gaps: List[CareerGap] = Field(default_factory=list)
    raw_text_length: int = Field(0, description="Length of processed text")
    sanitization_clean: bool = Field(True, description="Passed anti-injection & canvas sanitization")
    protected_attributes_masked: Dict[str, str] = Field(default_factory=dict)


class JobRequisition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str = Field(..., description="Unique job requisition identifier")
    title: str = Field(..., description="Target role title")
    domain: str = Field("fast_paced_tech", description="Domain profile: fast_paced_tech, stable_engineering, general_management")
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    min_years_experience: float = Field(0.0, ge=0.0)
    description: str = Field("", description="Full job description text")


# ==========================================
# 3. Module 1: Debiasing & Probe Schemas
# ==========================================

class ProbeAuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    protected_attribute: ProtectedAttribute
    probe_type: str = Field(..., description="LDA, Ridge, or Logistic Regression probe")
    leakage_score: float = Field(..., ge=0.0, le=1.0, description="Accuracy or R^2 of attribute predictability from embeddings")
    p_value: float = Field(..., description="Statistical significance")
    leakage_detected: bool = Field(..., description="Whether leakage exceeds safety threshold")
    remediation_recommended: str = Field("INLP or DANN projection")


class EmbeddingDebiasResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str
    original_dimension: int
    debiased_dimension: int
    debiasing_method_applied: str
    residual_leakage_score: float = Field(..., description="Post-debiasing probe leakage score")
    semantic_utility_retained: float = Field(..., ge=0.0, le=1.0, description="Cosine similarity with original semantic space")


# ==========================================
# 4. Module 2: Trajectory & Velocity Schemas
# ==========================================

class SkillDAGNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill_id: str
    name: str
    cluster: str
    complexity_level: float = Field(1.0, ge=1.0, le=5.0)
    prerequisites: List[str] = Field(default_factory=list)
    acquisition_timestamp: Optional[datetime] = None


class SkillVelocityResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str
    velocity_score: float = Field(..., ge=0.0, description="Calculated Skill Acquisition Velocity Index")
    trajectory_percentile: float = Field(..., ge=0.0, le=100.0)
    gap_count: int
    suppressed_gap_months: int
    active_learning_acceleration: float = Field(..., description="Non-linear acceleration multiplier")
    velocity_rationale: str


# ==========================================
# 5. Module 3: Security & Anti-Injection Schemas
# ==========================================

class CanvasAnomaly(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page_number: int
    anomaly_type: str = Field(..., description="white_text, zero_width, micro_text, font_camouflage")
    details: str
    bounding_box: Optional[List[float]] = None


class SecurityScanReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_safe: bool
    threat_level: SecurityThreatLevel
    canvas_anomalies: List[CanvasAnomaly] = Field(default_factory=list)
    injection_detected: bool
    injection_confidence: float = Field(0.0, ge=0.0, le=1.0)
    flagged_patterns: List[str] = Field(default_factory=list)
    canary_token_intact: bool
    sanitized_text: str


# ==========================================
# 6. Evaluation Scorecard & SHAP Explainability
# ==========================================

class SHAPFeatureContribution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature_name: str
    attribution_value: float = Field(..., description="Positive or negative contribution to match score")
    feature_category: str = Field(..., description="Skills, Experience, Velocity, Trajectory")
    description: str


class CandidateEvaluationScorecard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str
    job_id: str
    overall_match_score: float = Field(..., ge=0.0, le=100.0)
    semantic_skill_score: float = Field(..., ge=0.0, le=100.0)
    skill_velocity_score: float = Field(..., ge=0.0, le=100.0)
    experience_trajectory_score: float = Field(..., ge=0.0, le=100.0)
    fairness_adjusted_score: float = Field(..., ge=0.0, le=100.0)
    recommendation: str = Field(..., description="STRONG_MATCH, CONSIDER, REVIEW, UNQUALIFIED")
    shap_attributions: List[SHAPFeatureContribution] = Field(default_factory=list)
    gap_summary: str = ""
    security_verified: bool = True
    debiasing_applied: str = "hybrid"


# ==========================================
# 7. Module 4: Recruiter Audit & DOR Schemas
# ==========================================

class FrictionGateJustification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recruiter_id: str
    candidate_id: str
    job_id: str
    action: RecruiterAction
    primary_objective_reason: str = Field(..., description="e.g. Missing specific required certification X")
    rubric_criteria_unmet: List[str] = Field(..., min_length=1)
    detailed_notes: str = Field(..., min_length=15)
    confirmed_no_pii_relied: bool = Field(True)


class DisparateOverrideMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recruiter_id: str
    sample_period_start: str
    sample_period_end: str
    total_reviews: int
    total_overrides: int
    disparate_override_ratio: float = Field(..., description="DOR_r = P(Override Reject|Flagged) / P(Override Reject|Majority)")
    adverse_impact_ratio: float = Field(..., description="Four-Fifths Rule AIR value")
    z_score_disparity: float = Field(..., description="Statistical test for disparate override significance")
    risk_level: str = Field(..., description="NOMINAL, MONITORING, HIGH_RISK, CRITICAL_ALERT")
    calibration_training_assigned: bool = False


# ==========================================
# 8. Module 5: Multilingual Voice Assistant Schemas
# ==========================================

class VoiceQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query_text: Optional[str] = None
    audio_base64: Optional[str] = None
    language: str = Field("en", description="en, es, fr, de, ta")
    target_job_id: Optional[str] = None
    verbosity: VoiceVerbosityTier = VoiceVerbosityTier.SUMMARY


class AudioCueDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cue_id: str
    cue_type: str = Field(..., description="earcon, notification, alert, completion")
    frequency_hz: int
    duration_ms: int
    wcag_aria_label: str


class VoiceAssistantResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query_transcription: str
    spoken_rationale_text: str
    audio_stream_base64: Optional[str] = None
    audio_format: str = "audio/mp3"
    language_code: str
    verbosity: VoiceVerbosityTier
    top_candidates_evaluated: List[CandidateEvaluationScorecard] = Field(default_factory=list)
    accessibility_cues: List[AudioCueDescriptor] = Field(default_factory=list)
    response_latency_ms: float
