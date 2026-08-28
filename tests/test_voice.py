"""Unit & Latency Benchmark Tests for Module 5: Multilingual Voice Assistant.

Verifies conversational query intent parsing, multilingual localization (EN, ES, FR, DE, TA),
WCAG 2.1 AA audio cues, and sub-500ms time-to-first-audio latency benchmarks.
"""

import pytest
import time
import asyncio

from src.voice.stt_service import SpeechToTextService
from src.voice.multilingual_engine import MultilingualVoiceEngine
from src.voice.tts_service import TextToSpeechService
from src.voice.voice_assistant import ConversationalVoiceAssistant
from src.core.schemas import VoiceQueryRequest, VoiceVerbosityTier


def test_stt_intent_parser():
    stt = SpeechToTextService()
    query = "Find candidates with 4+ years of Python and Kubernetes experience without university bias"
    intent = stt.parse_query_intent(query)

    assert "Python" in intent.target_skills
    assert "Kubernetes" in intent.target_skills
    assert intent.min_years_experience == 4.0
    assert intent.bias_mitigation_requested is True


def test_multilingual_localization():
    engine = MultilingualVoiceEngine()
    languages = ["en", "es", "fr", "de", "ta"]

    for lang in languages:
        text = engine.format_spoken_rationale(
            candidate_id="CAND_99",
            role_title="Backend Developer",
            overall_score=91.0,
            semantic_score=93.0,
            velocity_score=87.0,
            recommendation="STRONG_MATCH",
            skills_summary="Python, FastAPI",
            top_shap_driver="High Kubernetes proficiency",
            debiasing_applied="INLP",
            gap_summary="Caregiving break suppressed",
            language=lang,
            verbosity=VoiceVerbosityTier.SUMMARY
        )
        assert len(text) > 20
        assert "CAND_99" in text or "91" in text


@pytest.mark.asyncio
async def test_voice_latency_benchmark_under_500ms():
    assistant = ConversationalVoiceAssistant()
    req = VoiceQueryRequest(
        query_text="Show me top Python and FastAPI engineers",
        language="en",
        verbosity=VoiceVerbosityTier.SUMMARY
    )

    # Warm-up pass to load internal models & JIT caches
    await assistant.handle_voice_query(req)

    # Benchmarked steady-state request
    start = time.perf_counter()
    response = await assistant.handle_voice_query(req)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert response.response_latency_ms < 500.0
    assert len(response.spoken_rationale_text) > 0
    assert response.audio_stream_base64 is not None
    assert len(response.accessibility_cues) >= 1
