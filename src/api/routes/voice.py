"""Module 5: Conversational Multilingual Voice Assistant API Endpoints.

Provides endpoints for processing conversational speech-to-text queries,
generating neural spoken rationales across 3 verbosity modes, and supporting WCAG 2.1 AA audio cues.
"""

from typing import Dict, List, Optional, Any
from fastapi import APIRouter
from pydantic import BaseModel

from src.core.schemas import (
    VoiceQueryRequest,
    VoiceAssistantResponse,
    VoiceVerbosityTier,
    AudioCueDescriptor
)
from src.voice.voice_assistant import ConversationalVoiceAssistant

router = APIRouter(prefix="/voice", tags=["Module 5: Conversational Multilingual Voice"])

voice_assistant = ConversationalVoiceAssistant()


@router.post("/query", response_model=VoiceAssistantResponse)
async def process_voice_query(request: VoiceQueryRequest):
    """Processes conversational recruiter voice query, runs semantic search and debiased evaluation,

    and streams synthesized spoken rationales with sub-500ms time-to-first-chunk latency.
    """
    response = await voice_assistant.handle_voice_query(request=request)
    return response


@router.get("/accessibility-cues/{event_type}")
async def get_wcag_audio_cues(event_type: str = "match_found"):
    """Returns WCAG 2.1 AA compliant auditory earcons, frequencies, and accessible ARIA descriptions."""
    return voice_assistant.multilingual.get_accessibility_cues(event_type=event_type)
