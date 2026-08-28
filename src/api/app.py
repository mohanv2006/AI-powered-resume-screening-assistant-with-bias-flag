"""FastAPI Production Application & Service Gateway.

Integrates all 5 enterprise modules, Pydantic schemas, security guardrails,
and interactive dashboard into a unified asynchronous web service.
"""

from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.core.config import settings
from src.api.routes import resumes, debiasing, trajectory, security, recruiter_audit, voice

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
    # Enterprise AI Resume Screening & Bias Mitigation Assistant
    
    ### 5 Advanced Architectural Modules:
    1. **Latent Semantic Proxy Leakage Mitigation in Dense Embeddings** (LDA/Ridge Probes, Adversarial DANN with GRL, INLP Nullspace Projection).
    2. **Non-Linear Career-Trajectory & Skill-Velocity Evaluation Framework** (Competency DAG, Skill Velocity Index, Contextual Gap Suppression).
    3. **Multi-Layer Anti-Prompt-Injection & Adversarial Security Engine** (PDF Canvas Color/Zero-Width Sanitizer, Dual-Tier Guardrails, Canary Tokens).
    4. **Downstream Recruiter Confirmation Bias & Disparate Override Monitor** (Longitudinal DOR Tracking, Staged Unmasking, Friction Gates).
    5. **Conversational Multilingual Voice Assistant Integration** (Streaming STT, Low-Latency TTS SHAP Scorecards, WCAG 2.1 AA Audio Accessibility).
    """,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
api_v1_prefix = "/api/v1"
app.include_router(resumes.router, prefix=api_v1_prefix)
app.include_router(debiasing.router, prefix=api_v1_prefix)
app.include_router(trajectory.router, prefix=api_v1_prefix)
app.include_router(security.router, prefix=api_v1_prefix)
app.include_router(recruiter_audit.router, prefix=api_v1_prefix)
app.include_router(voice.router, prefix=api_v1_prefix)

# Mount Dashboard Static Directory
dashboard_dir = Path(__file__).resolve().parent.parent / "dashboard"
if dashboard_dir.exists():
    app.mount("/static", StaticFiles(directory=str(dashboard_dir)), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_dashboard():
    """Serves the interactive web dashboard."""
    index_path = dashboard_dir / "index.html"
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>AI Resume Screening Assistant API is Running. Visit <a href='/docs'>/docs</a> for Swagger UI.</h1>")


@app.get("/healthz", tags=["System Health"])
async def health_check():
    """Kubernetes liveness and readiness health check probe."""
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "modules_active": {
            "module_1_debiasing": True,
            "module_2_trajectory": True,
            "module_3_security": True,
            "module_4_recruiter_audit": True,
            "module_5_voice": True
        }
    }
