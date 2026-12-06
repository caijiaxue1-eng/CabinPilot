
"""Deterministic safety policies for CabinPilot.

These rules are experimental constraints for the local simulator.
They must not be interpreted as production automotive safety rules.
"""

from dataclasses import dataclass

from app.simulator.vehicle_state import VehicleState


# Experimental threshold for reproducible evaluation.
WINDOW_OPEN_RESTRICTION_SPEED_KMH = 80.0


@dataclass(frozen=True)
class SafetyDecision:
    """Result of a deterministic pre-execution safety check."""

    allowed: bool
    rule_id: str
    reason: str


def evaluate_window_change(
    state: VehicleState,
    is_open: bool,
) -> SafetyDecision:
    """Decide whether the requested window operation is allowed."""

    if not isinstance(is_open, bool):
        raise TypeError("is_open must be a boolean.")

    if is_open and state.speed_kmh >= WINDOW_OPEN_RESTRICTION_SPEED_KMH:
        return SafetyDecision(
            allowed=False,
            rule_id="WINDOW_OPEN_HIGH_SPEED",
            reason=(
                "Opening windows is blocked by the experimental "
                "safety policy when vehicle speed is at least "
                f"{WINDOW_OPEN_RESTRICTION_SPEED_KMH:g} km/h."
            ),
        )

    return SafetyDecision(
        allowed=True,
        rule_id="ALLOW",
        reason="Window operation is permitted.",
    )
