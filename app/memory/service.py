"""Read and write user preferences through a LangGraph Store."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pydantic import ValidationError

if TYPE_CHECKING:
    from langgraph.store.base import BaseStore

from app.memory.models import ClimateMemoryDecision, ClimatePreference, HVACPreference

logger = logging.getLogger(__name__)

MEMORY_NAMESPACE_ROOT = "cabinpilot"
CLIMATE_PREFERENCE_KEY = "climate_temperature_c"
HVAC_PREFERENCE_KEY = "hvac_preferences"


def climate_preference_namespace(user_id: str) -> tuple[str, str, str]:
    """Return the namespace that isolates climate preferences by user."""
    normalized_user_id = user_id.strip()
    if not normalized_user_id:
        raise ValueError("user_id cannot be empty")

    return (MEMORY_NAMESPACE_ROOT, normalized_user_id, "preferences")


def get_climate_preference(
    store: BaseStore,
    user_id: str,
) -> ClimatePreference | None:
    """Load and validate one user's saved climate preference."""
    item = store.get(
        climate_preference_namespace(user_id),
        CLIMATE_PREFERENCE_KEY,
    )
    if item is None:
        return None

    try:
        return ClimatePreference.model_validate(item.value)
    except ValidationError:
        # Invalid or old-format records must never be passed to the agent as facts.
        logger.warning("Ignoring invalid climate memory for user_id=%s", user_id)
        return None


def save_climate_preference(
    store: BaseStore,
    user_id: str,
    decision: ClimateMemoryDecision,
) -> ClimatePreference | None:
    """Save or replace a user's climate preference when the decision allows it."""
    if not decision.should_save:
        return None

    # ClimateMemoryDecision validates that a temperature is present and in range.
    temperature = decision.temperature_c
    if temperature is None:  # Defensive guard for callers bypassing model validation.
        raise ValueError("A saved climate preference requires a temperature.")

    preference = ClimatePreference(
        temperature_c=temperature,
        evidence=decision.evidence,
        reason=decision.reason,
    )

    store.put(
        climate_preference_namespace(user_id),
        CLIMATE_PREFERENCE_KEY,
        preference.model_dump(mode="json"),
    )
    logger.info("Saved climate preference for user_id=%s", user_id)
    return preference


def get_hvac_preference(store: BaseStore, user_id: str) -> HVACPreference | None:
    item = store.get(climate_preference_namespace(user_id), HVAC_PREFERENCE_KEY)
    if item is None:
        return None
    try:
        return HVACPreference.model_validate(item.value)
    except ValidationError:
        logger.warning("Ignoring invalid HVAC memory for user_id=%s", user_id)
        return None


def save_hvac_preference(
    store: BaseStore, user_id: str, *, fan_speed: int | None,
    circulation_mode: str | None, evidence: str,
) -> HVACPreference:
    prior = get_hvac_preference(store, user_id) or HVACPreference()
    preference = HVACPreference(
        fan_speed=fan_speed if fan_speed is not None else prior.fan_speed,
        circulation_mode=circulation_mode if circulation_mode is not None else prior.circulation_mode,
        evidence=evidence,
    )
    store.put(climate_preference_namespace(user_id), HVAC_PREFERENCE_KEY, preference.model_dump(mode="json"))
    return preference


def forget_preferences(store: BaseStore, user_id: str, fields: set[str]) -> None:
    """Delete only the preference fields explicitly selected by this user."""
    namespace = climate_preference_namespace(user_id)
    if "temperature_c" in fields:
        store.delete(namespace, CLIMATE_PREFERENCE_KEY)
    hvac_fields = fields & {"fan_speed", "circulation_mode"}
    if not hvac_fields:
        return
    if hvac_fields == {"fan_speed", "circulation_mode"}:
        store.delete(namespace, HVAC_PREFERENCE_KEY)
        return
    prior = get_hvac_preference(store, user_id)
    if prior is None:
        return
    remaining = prior.model_copy(update={field: None for field in hvac_fields})
    if remaining.fan_speed is None and remaining.circulation_mode is None:
        store.delete(namespace, HVAC_PREFERENCE_KEY)
    else:
        store.put(namespace, HVAC_PREFERENCE_KEY, remaining.model_dump(mode="json"))


def describe_preferences(changes: dict[str, int | str]) -> str:
    labels = []
    if "temperature_c" in changes:
        labels.append(f"温度 {changes['temperature_c']}℃")
    if "fan_speed" in changes:
        labels.append(f"风量 {changes['fan_speed']} 档")
    if "circulation_mode" in changes:
        labels.append("内循环" if changes["circulation_mode"] == "inner" else "外循环")
    return "、".join(labels)


def save_preference_updates(store: BaseStore, user_id: str, changes: dict, evidence: str) -> str:
    if "temperature_c" in changes:
        decision = ClimateMemoryDecision(should_save=True, temperature_c=changes["temperature_c"], evidence=evidence)
        save_climate_preference(store, user_id, decision)
    if "fan_speed" in changes or "circulation_mode" in changes:
        save_hvac_preference(
            store, user_id, fan_speed=changes.get("fan_speed"),
            circulation_mode=changes.get("circulation_mode"), evidence=evidence,
        )
    return "已记住你的长期偏好：" + describe_preferences(changes) + "。"
