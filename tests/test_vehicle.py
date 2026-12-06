"""Offline unit tests for the deterministic vehicle simulator."""

import pytest

from app.simulator.vehicle_simulator import VehicleSimulator
from app.simulator.vehicle_state import VehicleState


def test_default_vehicle_state() -> None:
    simulator = VehicleSimulator()
    state = simulator.get_state()

    assert state.speed_kmh == 60.0
    assert state.battery_soc == 80.0
    assert state.climate_temperature_c == 26.0
    assert state.windows_open is False


def test_set_climate_temperature_updates_state() -> None:
    simulator = VehicleSimulator()

    updated = simulator.set_climate_temperature(24)

    assert updated.climate_temperature_c == 24.0
    assert simulator.get_state().climate_temperature_c == 24.0


def test_set_climate_rejects_out_of_range_temperature() -> None:
    simulator = VehicleSimulator()

    with pytest.raises(ValueError):
        simulator.set_climate_temperature(40)

    assert simulator.get_state().climate_temperature_c == 26.0


def test_get_state_returns_a_copy() -> None:
    simulator = VehicleSimulator()
    state_copy = simulator.get_state()
    state_copy.climate_temperature_c = 20

    assert simulator.get_state().climate_temperature_c == 26.0


def test_reset_restores_default_state() -> None:
    simulator = VehicleSimulator()
    simulator.set_climate_temperature(22)

    reset_state = simulator.reset()

    assert reset_state == VehicleState()
