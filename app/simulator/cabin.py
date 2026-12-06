"""Simulated cabin HVAC controls backed by the shared vehicle state."""
from __future__ import annotations

from threading import RLock
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.simulator.vehicle_simulator import vehicle_simulator


class CabinHVACState(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    fan_speed: int = Field(default=2, ge=0, le=5)
    circulation_mode: Literal["inner", "outer"] = "outer"
    front_defrost: bool = False


class CabinSimulator:
    """Combine the HVAC settings with the current vehicle state."""

    def __init__(self, base_simulator: Any):
        self._base = base_simulator
        self._hvac = CabinHVACState()
        self.lock = base_simulator.lock if hasattr(base_simulator, "lock") else RLock()
        self._history: list[dict[str, Any]] = []

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            base_state = self._base.get_state()
            if hasattr(base_state, "model_dump"):
                base = base_state.model_dump(mode="json")
            elif isinstance(base_state, dict):
                base = dict(base_state)
            else:
                raise TypeError("Underlying simulator state must be a Pydantic model or dict")
            return {**base, **self._hvac.model_dump(mode="json")}

    def get_history(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(item) for item in self._history]

    def reset_hvac(self) -> dict[str, Any]:
        """Reset HVAC settings and their event history."""
        with self.lock:
            self._hvac = CabinHVACState()
            self._history.clear()
            return self.get_state()

    def _apply(self, field: str, value: Any) -> dict[str, Any]:
        with self.lock:
            prior = self._hvac.model_copy(deep=True)
            # Assignment is Pydantic-validated, but callers also enforce strict
            # input types to avoid bool-as-int or implicit coercion.
            setattr(self._hvac, field, value)
            after = self.get_state()
            if prior.model_dump().get(field) != value:
                self._history.append({"action": field, "before": getattr(prior, field), "after": value})
            return after

    def set_fan_speed(self, level: int) -> dict[str, Any]:
        if type(level) is not int or not 0 <= level <= 5:
            raise ValueError("风量必须为0～5之间的整数档位")
        return self._apply("fan_speed", level)

    def set_air_circulation(self, mode: Literal["inner", "outer"]) -> dict[str, Any]:
        if not isinstance(mode, str) or mode not in ("inner", "outer"):
            raise ValueError("循环模式只能是inner（内循环）或outer（外循环）")
        return self._apply("circulation_mode", mode)

    def set_front_defrost(self, enabled: bool) -> dict[str, Any]:
        if type(enabled) is not bool:
            raise ValueError("除雾开关必须为布尔值")
        return self._apply("front_defrost", enabled)

    def inject_speed_for_test(self, speed_kmh: float) -> dict[str, Any]:
        """Set the simulated speed used by the window safety policy."""
        if type(speed_kmh) not in (int, float) or not 0 <= speed_kmh <= 300:
            raise ValueError("模拟车速必须在0～300 km/h之间")
        with self.lock:
            if hasattr(self._base, "set_telemetry"):
                self._base.set_telemetry(speed_kmh=speed_kmh)
            else:
                self._base._state.speed_kmh = float(speed_kmh)
            return self.get_state()


cabin_simulator = CabinSimulator(vehicle_simulator)
