"""Role-Specific Sensitivity Matrix Loader & Configuration Schema.

Loads YAML configuration defining domain half-lives, complexity multipliers,
and gap penalty suppression policies.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import yaml
from pydantic import BaseModel, Field

from src.core.config import settings


class RoleSensitivityProfile(BaseModel):
    domain_name: str
    decay_half_life_months: float = Field(36.0, gt=0)
    recency_decay_alpha: float = Field(0.03, gt=0)
    acceleration_multiplier: float = Field(1.20, ge=1.0)
    complexity_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "foundational": 1.0,
            "intermediate": 1.8,
            "advanced": 2.8,
            "expert_architect": 4.0
        }
    )
    gap_penalty_suppression: Dict[str, float] = Field(
        default_factory=lambda: {
            "Upskilling_Education": 1.00,
            "Caregiving_Family": 0.95,
            "OpenSource_Independent": 1.00,
            "Medical_Health": 0.95,
            "Military_Civic": 1.00,
            "Career_Transition": 0.85,
            "Unspecified": 0.30
        }
    )


class SensitivityMatrixManager:
    """Manages role-specific sensitivity matrices and domain policies."""

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or settings.SENSITIVITY_CONFIG_PATH
        self.profiles: Dict[str, RoleSensitivityProfile] = {}
        self.default_role: str = "fast_paced_tech"
        self._load_config()

    def _load_config(self):
        if self.config_path.exists():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    self.default_role = data.get("default_role_profile", "fast_paced_tech")
                    for role_key, role_data in data.get("roles", {}).items():
                        self.profiles[role_key] = RoleSensitivityProfile(**role_data)
                    return
            except Exception:
                pass

        # Fallback in-memory default profile
        self.profiles["fast_paced_tech"] = RoleSensitivityProfile(
            domain_name="Fast-Paced Modern Tech / Cloud / AI",
            decay_half_life_months=24.0,
            recency_decay_alpha=0.05,
            acceleration_multiplier=1.35
        )
        self.profiles["stable_engineering"] = RoleSensitivityProfile(
            domain_name="Foundational & Systems Engineering",
            decay_half_life_months=60.0,
            recency_decay_alpha=0.015,
            acceleration_multiplier=1.10
        )
        self.profiles["general_management"] = RoleSensitivityProfile(
            domain_name="Leadership, Project Management & Operations",
            decay_half_life_months=48.0,
            recency_decay_alpha=0.02,
            acceleration_multiplier=1.15
        )

    def get_profile(self, role_domain: str = "fast_paced_tech") -> RoleSensitivityProfile:
        """Retrieves calibrated profile for the specified role domain."""
        if role_domain in self.profiles:
            return self.profiles[role_domain]
        return self.profiles.get(self.default_role, list(self.profiles.values())[0])
