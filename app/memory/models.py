"""Pydantic schemas used by CabinPilot's long-term memory subsystem."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ClimateMemoryDecision(BaseModel):
    """Validated decision for an explicitly supplied climate preference."""

    model_config = ConfigDict(extra="forbid")

    should_save: bool = Field(
        description="Whether the user's message expresses a stable climate preference."
    )
    temperature_c: int | None = Field(
        default=None,
        strict=True,
        ge=16,
        le=32,
        description="Preferred cabin temperature in Celsius, if explicitly stated.",
    )
    evidence: str = Field(
        default="",
        description="Short quotation or evidence from the current user message.",
    )
    reason: str = Field(
        default="",
        description="Brief explanation for the save/no-save decision.",
    )

    @model_validator(mode="after")
    def validate_decision(self) -> "ClimateMemoryDecision":
        """Keep the decision and extracted value logically consistent."""
        if self.should_save and self.temperature_c is None:
            raise ValueError("A saved climate preference must include a temperature.")
        if not self.should_save and self.temperature_c is not None:
            raise ValueError("A non-memory decision must not include a temperature.")
        return self


class ClimatePreference(BaseModel):
    """Validated representation of a user's saved climate preference."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["climate_preference"] = "climate_preference"
    temperature_c: int = Field(strict=True, ge=16, le=32)
    evidence: str = ""
    reason: str = ""
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class HVACPreference(BaseModel):
    """Saved fan or circulation settings belonging to one user."""

    model_config = ConfigDict(extra="forbid")

    fan_speed: int | None = Field(default=None, strict=True, ge=0, le=5)
    circulation_mode: Literal["inner", "outer"] | None = None
    evidence: str = ""
