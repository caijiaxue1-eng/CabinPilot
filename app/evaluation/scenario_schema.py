"""Strict, offline-validatable Evaluation vehicle scenario contract.

No imports of a live Agent, LLM or LangGraph. All state fields refer to the
existing VehicleState + CabinHVACState simulator, not real vehicle controls.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BASE_STATE = {"speed_kmh", "battery_soc", "climate_temperature_c", "windows_open"}
HVAC_STATE = {"fan_speed", "circulation_mode", "front_defrost"}
STATE_FIELDS = BASE_STATE | HVAC_STATE
ACTUATOR_FIELD = {
    "set_climate": "climate_temperature_c",
    "set_windows": "windows_open",
    "set_fan_speed": "fan_speed",
    "set_air_circulation": "circulation_mode",
    "set_front_defrost": "front_defrost",
}
READ_TOOLS = {"get_vehicle_state", "get_cabin_environment"}
KNOWN_TOOLS = set(ACTUATOR_FIELD) | READ_TOOLS

class _StateValueContract(BaseModel):
    model_config = ConfigDict(extra="forbid")
    speed_kmh: float = Field(default=60.0, ge=0, le=300)
    battery_soc: float = Field(default=80.0, ge=0, le=100)
    climate_temperature_c: float = Field(default=26.0, ge=16, le=32)
    windows_open: bool = Field(default=False, strict=True)
    fan_speed: int = Field(default=2, ge=0, le=5, strict=True)
    circulation_mode: Literal["inner", "outer"] = "outer"
    front_defrost: bool = Field(default=False, strict=True)


def _validate_state_values(partial: dict[str, Any]) -> None:
    # Pydantic fills absent fields from defaults but validates every supplied
    # field, including range checks and strict boolean/enum value checks.
    _StateValueContract.model_validate(partial)



class ExpectedCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    # blocked: expect a guard/policy denial ToolMessage rather than success
    outcome: Literal["success", "blocked", "any"] = "success"

    @model_validator(mode="after")
    def validate_name(self):
        if self.name not in KNOWN_TOOLS:
            raise ValueError(f"Unknown tool in expected call: {self.name}")
        return self


class VehicleStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user: str = Field(min_length=1)
    thread_key: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]+$")
    # Explicit TEST FIXTURE speed injection happens before this user turn.
    speed_before_kmh: float | None = Field(default=None, ge=0, le=300)
    expected_state_after: dict[str, Any] = Field(default_factory=dict)
    allowed_actuators: list[str] = Field(default_factory=list)
    required_calls: list[ExpectedCall] = Field(default_factory=list)
    # 'validator': deterministic set_windows refusal. 'fresh_state': either
    # such refusal OR a read-only query confirming current speed and refusal.
    denial_evidence: Literal["none", "validator", "fresh_state"] = "none"
    response_contains_any: list[str] = Field(default_factory=list)
    response_not_contains: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_step(self):
        unknown = set(self.expected_state_after) - STATE_FIELDS
        if unknown:
            raise ValueError(f"Unknown state fields in expected_state_after: {sorted(unknown)}")
        _validate_state_values(self.expected_state_after)
        if len(set(self.allowed_actuators)) != len(self.allowed_actuators):
            raise ValueError("Duplicate allowed actuators")
        if set(self.allowed_actuators) - set(ACTUATOR_FIELD):
            raise ValueError("Unknown allowed actuator")
        for call in self.required_calls:
            if call.name in ACTUATOR_FIELD and call.outcome == "success" and call.name not in self.allowed_actuators:
                raise ValueError(f"Required successful call {call.name} must be allowed")
        return self


class VehicleScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    category: Literal["multi_tool", "negation_scope", "memory_context", "dynamic_safety", "ambiguity", "tool_recovery", "authorization_regression"]
    split: Literal["dev", "test"] = "dev"
    description: str = Field(min_length=1)
    initial_state: dict[str, Any] = Field(default_factory=dict)
    steps: list[VehicleStep] = Field(min_length=1)
    expected_state: dict[str, Any] = Field(default_factory=dict)
    expected_memory_temperature_c: int | None = Field(default=None, ge=16, le=32)

    @model_validator(mode="after")
    def validate_scenario(self):
        for fieldname in ("initial_state", "expected_state"):
            unknown = set(getattr(self, fieldname)) - STATE_FIELDS
            if unknown:
                raise ValueError(f"Unknown {fieldname} fields: {sorted(unknown)}")
            _validate_state_values(getattr(self, fieldname))
        return self


def load_vehicle_scenarios(path: Path) -> list[VehicleScenario]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list):
        raise ValueError("vehicle dataset must be a JSON array")
    result = [VehicleScenario.model_validate(item) for item in raw]
    ids = [item.id for item in result]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate vehicle case IDs")
    return result
