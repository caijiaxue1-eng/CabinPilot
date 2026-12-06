"""Offline unit tests for memory validation, isolation, and updates."""

import pytest
from pydantic import ValidationError

from app.memory.models import ClimateMemoryDecision
from app.memory.service import (
    get_climate_preference,
    save_climate_preference,
)


class FakeStore:
    """Minimal synchronous Store fake; keeps these tests independent of LangGraph."""

    def __init__(self) -> None:
        self._items = {}

    def get(self, namespace, key):
        value = self._items.get((tuple(namespace), key))
        return None if value is None else type("Item", (), {"value": value})()

    def put(self, namespace, key, value):
        self._items[(tuple(namespace), key)] = value


def test_save_and_retrieve_climate_preference() -> None:
    store = FakeStore()
    decision = ClimateMemoryDecision(
        should_save=True,
        temperature_c=24,
        evidence="我习惯把空调设置为24度",
        reason="用户明确表达长期习惯",
    )

    save_climate_preference(store, "user-a", decision)
    preference = get_climate_preference(store, "user-a")

    assert preference is not None
    assert preference.temperature_c == 24
    assert preference.evidence == "我习惯把空调设置为24度"


def test_new_preference_overwrites_previous_value() -> None:
    store = FakeStore()
    first = ClimateMemoryDecision(should_save=True, temperature_c=24)
    second = ClimateMemoryDecision(should_save=True, temperature_c=26)

    save_climate_preference(store, "user-a", first)
    save_climate_preference(store, "user-a", second)

    preference = get_climate_preference(store, "user-a")
    assert preference is not None
    assert preference.temperature_c == 26


def test_users_are_isolated_by_namespace() -> None:
    store = FakeStore()
    decision = ClimateMemoryDecision(should_save=True, temperature_c=24)
    save_climate_preference(store, "user-a", decision)

    assert get_climate_preference(store, "user-a") is not None
    assert get_climate_preference(store, "user-b") is None


def test_non_memory_decision_does_not_write() -> None:
    store = FakeStore()
    decision = ClimateMemoryDecision(should_save=False)

    assert save_climate_preference(store, "user-a", decision) is None
    assert get_climate_preference(store, "user-a") is None


def test_invalid_temperature_is_rejected_by_schema() -> None:
    with pytest.raises(ValidationError):
        ClimateMemoryDecision(should_save=True, temperature_c=40)


def test_inconsistent_decision_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ClimateMemoryDecision(should_save=True, temperature_c=None)

    with pytest.raises(ValidationError):
        ClimateMemoryDecision(should_save=False, temperature_c=24)


def test_corrupt_memory_is_not_used_as_a_preference() -> None:
    store = FakeStore()
    store.put(
        ("cabinpilot", "user-a", "preferences"),
        "climate_temperature_c",
        {"type": "climate_preference", "temperature_c": 99},
    )

    assert get_climate_preference(store, "user-a") is None
