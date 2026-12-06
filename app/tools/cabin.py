"""Safe, deterministic LangChain tools for vehicle cabin environment controls."""
from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool

from app.simulator.cabin import cabin_simulator


def _result(action: str, operation) -> dict:
    with cabin_simulator.lock:
        before = cabin_simulator.get_state()
        try:
            after = operation()
            changed = {key for key in before if before[key] != after[key]}
            field = {
                "set_fan_speed": "fan_speed",
                "set_air_circulation": "circulation_mode",
                "set_front_defrost": "front_defrost",
            }[action]
            # A successful no-op is valid. No unrelated state may change.
            if not changed.issubset({field}):
                raise RuntimeError("vehicle VALIDATOR: unrelated state changed")
            return {
                "success": True,
                "validator_passed": True,
                "message": "车内环境设置已生效（模拟器）",
                "vehicle_state": after,
            }
        except (ValueError, TypeError) as exc:
            return {"success": False, "validator_passed": True, "error": str(exc),
                    "vehicle_state": cabin_simulator.get_state()}


@tool
def get_cabin_environment() -> dict:
    """查询当前模拟车辆及座舱环境：车速、电量、温度、车窗、风量、内外循环和除雾。"""
    return cabin_simulator.get_state()


@tool
def set_fan_speed(level: int) -> dict:
    """设置座舱空调风量档位，整数0～5；0为关闭风量，不表示关闭空调电源。"""
    return _result("set_fan_speed", lambda: cabin_simulator.set_fan_speed(level))


@tool
def set_air_circulation(mode: Literal["inner", "outer"]) -> dict:
    """选择空气循环模式：inner为内循环，outer为外循环。"""
    return _result("set_air_circulation", lambda: cabin_simulator.set_air_circulation(mode))


@tool
def set_front_defrost(enabled: bool) -> dict:
    """开启或关闭模拟前挡风玻璃除雾模式（布尔值）。"""
    return _result("set_front_defrost", lambda: cabin_simulator.set_front_defrost(enabled))
