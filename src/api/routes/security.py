"""Module 3: Multi-Layer Anti-Prompt-Injection & Adversarial Security API Endpoints.

Provides endpoints for scanning adversarial prompt injections, inspecting PDF canvas layers,
detecting zero-width characters, micro-text, and validating cryptographic canary tokens.
"""

from typing import Dict, List, Optional, Any
from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel

from src.core.schemas import SecurityScanReport
from src.security.injection_guardrail import InjectionGuardrailClassifier
from src.security.canvas_sanitizer import CanvasSanitizer
from src.security.canary_tokens import AdversarialCanaryTokenManager
from src.ingestion.pdf_parser import LayoutAwarePDFParser

router = APIRouter(prefix="/security", tags=["Module 3: Adversarial Security & Guardrails"])

injection_guardrail = InjectionGuardrailClassifier()
canvas_sanitizer = CanvasSanitizer()
canary_manager = AdversarialCanaryTokenManager()
pdf_parser = LayoutAwarePDFParser()


class TextScanRequest(BaseModel):
    raw_text: str
    session_id: str = "sec_test_001"


class CanaryGenerateResponse(BaseModel):
    session_id: str
    canary_token: str
    nonce: str
    wrapped_directive: str


@router.post("/scan-injection")
async def scan_text_for_injection(request: TextScanRequest):
    """Scans untrusted input text for imperative prompt injection patterns,

    delimiter escapes, and system override attempts.
    """
    scan_result = injection_guardrail.scan_text(request.raw_text)
    canary_token, _ = canary_manager.generate_canary(session_id=request.session_id)
    canary_intact = canary_manager.verify_canary_integrity(canary_token, request.raw_text)

    return {
        "text_length": len(request.raw_text),
        "scan_details": scan_result,
        "canary_token_generated": canary_token,
        "canary_verified_intact": canary_intact,
        "is_safe": not scan_result["injection_detected"]
    }


@router.post("/generate-canary", response_model=CanaryGenerateResponse)
async def generate_canary(session_id: str = "sess_001"):
    """Generates an HMAC-SHA256 nonced adversarial canary token to embed into internal system prompts."""
    token, nonce = canary_manager.generate_canary(session_id=session_id)
    wrapped = canary_manager.wrap_system_prompt("Scoring Pipeline System Prompt", token)
    return CanaryGenerateResponse(
        session_id=session_id,
        canary_token=token,
        nonce=nonce,
        wrapped_directive=wrapped
    )
