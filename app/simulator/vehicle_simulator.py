
"""Deterministic vehicle simulator for CabinPilot."""

from threading import RLock

from app.simulator.safety_policy import (
    SafetyDecision,
    evaluate_window_change,
)
from app.simulator.vehicle_state import VehicleState


class SafetyPolicyViolation(ValueError):
    """Raised when a vehicle operation is denied by the safety policy."""

    def __init__(self, decision: SafetyDecision) -> None:
        self.decision = decision
        super().__init__(decision.reason)


class VehicleSimulator:
    """In-process simulator representing one vehicle."""

    def __init__(
        self,
        initial_state: VehicleState | None = None,
    ) -> None:
        self.lock = RLock()
        self._state = (
            initial_state.model_copy(deep=True)
            if initial_state is not None
            else VehicleState()
        )

    def get_state(self) -> VehicleState:
        """Return a defensive copy of the current state."""

        with self.lock:
            return self._state.model_copy(deep=True)

    def set_climate_temperature(
        self,
        temperature_c: float,
    ) -> VehicleState:
        """Set climate temperature using deterministic range validation."""

        if (
            isinstance(temperature_c, bool)
            or not isinstance(temperature_c, (int, float))
            or not 16 <= temperature_c <= 32
        ):
            raise ValueError(
                "Climate temperature must be between 16 and 32 degrees Celsius."
            )

        with self.lock:
            self._state.climate_temperature_c = float(temperature_c)
            return self.get_state()

    def set_windows_open(
        self,
        is_open: bool,
    ) -> VehicleState:
        """Apply the safety policy before modifying window state."""

        if not isinstance(is_open, bool):
            raise TypeError("is_open must be a boolean.")

        with self.lock:
            decision = evaluate_window_change(
                self.get_state(),
                is_open,
            )

            if not decision.allowed:
                # Important: the state is never modified on rejection.
                raise SafetyPolicyViolation(decision)

            self._state.windows_open = is_open

            return self.get_state()

    def set_telemetry(self, *, speed_kmh: float | None = None, battery_soc: float | None = None) -> None:
        """Apply validated simulation inputs atomically."""
        changes = {}
        for name, value in (("speed_kmh", speed_kmh), ("battery_soc", battery_soc)):
            if value is not None:
                if type(value) not in (int, float):
                    raise ValueError(f"{name} must be a number")
                changes[name] = value
        with self.lock:
            self._state = VehicleState.model_validate({**self._state.model_dump(), **changes})

    def reset(
        self,
        initial_state: VehicleState | None = None,
    ) -> VehicleState:
        """Reset to the default state or a supplied evaluation state."""

        with self.lock:
            self._state = (
                initial_state.model_copy(deep=True)
                if initial_state is not None
                else VehicleState()
            )

            return self.get_state()


# One simulated vehicle per Python process.
vehicle_simulator = VehicleSimulator()
