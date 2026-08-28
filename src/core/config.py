"""Enterprise Configuration Module for AI Resume Screening & Bias Mitigation Assistant.

Handles environment-based configuration, model checkpoints, algorithmic debiasing thresholds,
security guardrails, and role sensitivity settings.
"""

from pathlib import Path
from typing import Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SystemSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Service & App Identity
    APP_NAME: str = "AI Resume Screening & Bias Mitigation Engine"
    APP_VERSION: str = "2.5.0-enterprise"
    ENVIRONMENT: str = "production"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Base Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    CONFIG_DIR: Path = BASE_DIR / "config"
    SENSITIVITY_CONFIG_PATH: Path = CONFIG_DIR / "sensitivity_matrix.yaml"

    # Security & Adversarial Guardrails
    CANARY_SECRET_KEY: str = "sec_canary_enterprise_hmac_9948274a7b"
    CANARY_TOKEN_PREFIX: str = "CANARY_SEC_TOKEN_"
    MAX_RESUME_FILE_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB
    MIN_DETECTABLE_FONT_SIZE_PT: float = 2.0
    BACKGROUND_FONT_DELTA_E_THRESHOLD: float = 8.0  # RGB/Luminance distance for white-text detection
    PROMPT_INJECTION_CONFIDENCE_THRESHOLD: float = 0.70

    # Semantic Embedding & Taxonomic Matching
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-mpnet-base-v2"
    FALLBACK_EMBEDDING_DIM: int = 768
    SIMILARITY_THRESHOLD: float = 0.65
    CROSS_ENCODER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Module 1: Latent Debiasing & Probe Auditor Settings
    DEFAULT_DEBIASING_METHOD: str = "hybrid"  # options: none, inlp, dann, hybrid
    INLP_MAX_ITERATIONS: int = 40
    INLP_CONVERGENCE_ACCURACY: float = 0.52  # Target accuracy close to random chance (50%)
    DANN_HIDDEN_DIM: int = 256
    DANN_ADVERSARY_LAMBDA: float = 0.45
    DANN_EPOCHS: int = 25
    DANN_LEARNING_RATE: float = 1e-3

    # Module 2: Career Trajectory & Skill-Velocity
    DEFAULT_HALF_LIFE_MONTHS: float = 36.0
    VELOCITY_ACCELERATION_FACTOR: float = 1.25

    # Module 4: Recruiter Behavioral Monitoring & Disparate Override Ratio (DOR)
    DOR_ALERT_THRESHOLD_HIGH: float = 1.35   # >1.35 indicates disproportionate adverse override
    DOR_ALERT_THRESHOLD_LOW: float = 0.75    # <0.75 indicates reverse disparate override
    MIN_OVERRIDE_SAMPLE_SIZE: int = 5
    ENABLE_FRICTION_GATES: bool = True

    # Module 5: Multilingual Voice Assistant
    DEFAULT_VOICE_LANGUAGE: str = "en"
    SUPPORTED_LANGUAGES: List[str] = Field(
        default_factory=lambda: ["en", "es", "fr", "de", "ta"]
    )
    DEFAULT_VOICE_VERBOSITY: str = "summary"  # summary, detailed_metrics, fairness_audit
    VOICE_STREAM_CHUNK_MS: int = 150
    EDGE_TTS_VOICES: Dict[str, str] = Field(
        default_factory=lambda: {
            "en": "en-US-JennyNeural",
            "es": "es-ES-ElviraNeural",
            "fr": "fr-FR-DeniseNeural",
            "de": "de-DE-KatjaNeural",
            "ta": "ta-IN-PallaviNeural"
        }
    )


# Singleton Instance
settings = SystemSettings()
