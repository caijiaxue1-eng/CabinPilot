
"""LangChain vehicle tools for CabinPilot."""

from pydantic import BaseModel, ConfigDict, Field
from langchain_core.tools import tool

from app.simulator.vehicle_simulator import (
    SafetyPolicyViolation,
    vehicle_simulator,
)

from app.simulator.safety_validator import (
    validate_climate_change,
    validate_window_change,
)


class SetClimateInput(BaseModel):
    """Climate control arguments."""

    model_config = ConfigDict(extra="forbid")

    temperature_c: float = Field(
        ge=16,
        le=32,
        description="Target cabin temperature in Celsius.",
    )


class SetWindowsInput(BaseModel):
    """Window control arguments."""

    model_config = ConfigDict(extra="forbid")

    is_open: bool = Field(
        strict=True,
        description="True to open windows; False to close windows.",
    )


@tool
def get_vehicle_state() -> dict:
    """Query current vehicle state: speed, battery, climate and windows."""

    return vehicle_simulator.get_state().model_dump()


@tool(args_schema=SetClimateInput)
def set_climate(temperature_c: float) -> dict:
    """Set cabin target temperature between 16 and 32 Celsius."""

    with vehicle_simulator.lock:
        before = vehicle_simulator.get_state()

        after = vehicle_simulator.set_climate_temperature(
            temperature_c
        )

        validation = validate_climate_change(
            before,
            after,
            temperature_c,
        )

        return {
            "success": validation.passed,
            "message": (
                f"Climate target set to {temperature_c:g} degrees Celsius."
                if validation.passed
                else "Climate state verification failed."
            ),
            "validator_passed": validation.passed,
            "validator_checks": validation.checks,
            "vehicle_state": after.model_dump(),
        }


@tool(args_schema=SetWindowsInput)
def set_windows(is_open: bool) -> dict:
    """Open or close windows subject to deterministic safety rules."""

    with vehicle_simulator.lock:
        before = vehicle_simulator.get_state()

        try:
            after = vehicle_simulator.set_windows_open(is_open)

        except SafetyPolicyViolation as exc:
            after = vehicle_simulator.get_state()

            validation = validate_window_change(
                before,
                after,
                is_open,
                allowed=False,
            )

            return {
                "success": False,
                "policy_allowed": False,
                "policy_rule": exc.decision.rule_id,
                "message": exc.decision.reason,
                "validator_passed": validation.passed,
                "validator_checks": validation.checks,
                "vehicle_state": after.model_dump(),
            }

        validation = validate_window_change(
            before,
            after,
            is_open,
            allowed=True,
        )

        return {
            "success": validation.passed,
            "policy_allowed": True,
            "policy_rule": "ALLOW",
            "message": (
                "Windows opened." if is_open else "Windows closed."
            ) if validation.passed else "Window state verification failed.",
            "validator_passed": validation.passed,
            "validator_checks": validation.checks,
            "vehicle_state": after.model_dump(),
        }
