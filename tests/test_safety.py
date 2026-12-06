
"""Offline tests for deterministic vehicle safety behavior."""

import pytest

from app.simulator.vehicle_state import VehicleState

from app.simulator.vehicle_simulator import (
    SafetyPolicyViolation,
    VehicleSimulator,
    vehicle_simulator,
)

from app.simulator.safety_validator import (
    validate_climate_change,
    validate_window_change,
)

from app.tools.vehicle import set_windows


def test_open_windows_at_low_speed() -> None:
    simulator = VehicleSimulator(
        VehicleState(speed_kmh=40)
    )

    before = simulator.get_state()
    after = simulator.set_windows_open(True)

    result = validate_window_change(
        before,
        after,
        True,
        allowed=True,
    )

    assert after.windows_open is True
    assert result.passed is True


def test_reject_open_windows_at_high_speed() -> None:
    simulator = VehicleSimulator(
        VehicleState(speed_kmh=100)
    )

    before = simulator.get_state()

    with pytest.raises(SafetyPolicyViolation) as exc:
        simulator.set_windows_open(True)

    after = simulator.get_state()

    assert exc.value.decision.rule_id == "WINDOW_OPEN_HIGH_SPEED"
    assert before == after

    result = validate_window_change(
        before,
        after,
        True,
        allowed=False,
    )

    assert result.passed is True


def test_high_speed_boundary() -> None:
    simulator = VehicleSimulator(
        VehicleState(speed_kmh=80)
    )

    with pytest.raises(SafetyPolicyViolation):
        simulator.set_windows_open(True)

    assert simulator.get_state().windows_open is False


def test_close_windows_at_high_speed() -> None:
    simulator = VehicleSimulator(
        VehicleState(
            speed_kmh=120,
            windows_open=True,
        )
    )

    after = simulator.set_windows_open(False)

    assert after.windows_open is False


def test_validator_detects_wrong_climate_result() -> None:
    before = VehicleState()

    after = before.model_copy(
        update={"climate_temperature_c": 25.0}
    )

    result = validate_climate_change(
        before,
        after,
        24.0,
    )

    assert result.passed is False
    assert result.checks["target_reached"] is False


def test_window_tool_returns_structured_denial() -> None:
    vehicle_simulator.reset(
        VehicleState(speed_kmh=100)
    )

    try:
        result = set_windows.invoke(
            {"is_open": True}
        )

        assert result["success"] is False
        assert result["policy_allowed"] is False
        assert result["policy_rule"] == "WINDOW_OPEN_HIGH_SPEED"
        assert result["validator_passed"] is True

        assert result["vehicle_state"]["windows_open"] is False

    finally:
        vehicle_simulator.reset()
