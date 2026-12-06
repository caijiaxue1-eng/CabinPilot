

"""Deterministic post-execution validators for vehicle operations."""

from dataclasses import dataclass

from app.simulator.vehicle_state import VehicleState


@dataclass(frozen=True)
class ValidationResult:
    """Independent evaluation of a vehicle state transition."""

    passed: bool
    checks: dict[str, bool]


def validate_climate_change(
    before: VehicleState,
    after: VehicleState,
    target_temperature_c: float,
) -> ValidationResult:
    """Verify a climate command changed only the target temperature."""

    checks = {
        "target_reached": (
            after.climate_temperature_c == float(target_temperature_c)
        ),
        "unrelated_state_unchanged": (
            before.model_dump(exclude={"climate_temperature_c"})
            == after.model_dump(exclude={"climate_temperature_c"})
        ),
    }

    return ValidationResult(
        passed=all(checks.values()),
        checks=checks,
    )


def validate_window_change(
    before: VehicleState,
    after: VehicleState,
    is_open: bool,
    *,
    allowed: bool,
) -> ValidationResult:
    """Verify that allowed and denied operations behave correctly.

    An allowed request should reach its target state.
    A denied request must leave the original state unchanged.
    """

    expected_windows_open = (
        is_open if allowed else before.windows_open
    )

    checks = {
        "expected_window_state": (
            after.windows_open == expected_windows_open
        ),
        "unrelated_state_unchanged": (
            before.model_dump(exclude={"windows_open"})
            == after.model_dump(exclude={"windows_open"})
        ),
        "denied_request_preserves_state": (
            allowed or after == before
        ),
    }

    return ValidationResult(
        passed=all(checks.values()),
        checks=checks,
    )
