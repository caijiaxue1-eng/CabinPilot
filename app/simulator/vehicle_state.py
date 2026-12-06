"""Typed vehicle state used by the local CabinPilot simulator."""

from pydantic import BaseModel, ConfigDict, Field


class VehicleState(BaseModel):
    """Minimal state model for the current text-only project phase."""

    model_config = ConfigDict(
        validate_assignment=True,
        extra="forbid",
    )

    speed_kmh: float = Field(default=60.0, ge=0, le=300, description="Vehicle speed")
    battery_soc: float = Field(default=80.0, ge=0, le=100, description="Battery level (%)")
    climate_temperature_c: float = Field(
        default=26.0,
        ge=16,
        le=32,
        description="Climate target temperature (°C)",
    )
    windows_open: bool = Field(default=False, description="Whether the windows are open")
