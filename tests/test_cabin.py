"""No-network vehicle regression; baseline simulator and safety policy untouched."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from app.safety.authorization import authorize_tool_call
from app.simulator.cabin import CabinSimulator


class FakeBaseState(BaseModel):
    speed_kmh: float = 60
    battery_soc: float = 80
    climate_temperature_c: float = 26
    windows_open: bool = False


class FakeBase:
    def __init__(self):
        self._state = FakeBaseState()

    def get_state(self):
        return self._state.model_copy(deep=True)


@pytest.fixture
def cabin():
    return CabinSimulator(FakeBase())


def permit(name, text, **args):
    return authorize_tool_call({"name": name, "args": args}, [text]).allowed


def test_default_merged_state(cabin):
    state = cabin.get_state()
    assert state["speed_kmh"] == 60
    assert state["windows_open"] is False
    assert state["fan_speed"] == 2
    assert state["circulation_mode"] == "outer"
    assert state["front_defrost"] is False


def test_three_new_controls_have_no_unrelated_side_effects(cabin):
    before = cabin.get_state()
    cabin.set_fan_speed(4)
    cabin.set_air_circulation("inner")
    cabin.set_front_defrost(True)
    after = cabin.get_state()
    for name in ("speed_kmh", "battery_soc", "climate_temperature_c", "windows_open"):
        assert after[name] == before[name]
    assert (after["fan_speed"], after["circulation_mode"], after["front_defrost"]) == (4, "inner", True)
    assert len(cabin.get_history()) == 3


@pytest.mark.parametrize("invalid", [-1, 6, 2.5, True, "3", None])
def test_fan_invalid_rejected_atomically(cabin, invalid):
    before = cabin.get_state()
    with pytest.raises(ValueError):
        cabin.set_fan_speed(invalid)
    assert cabin.get_state() == before


@pytest.mark.parametrize("invalid", ["auto", "INNER", 2, None])
def test_circulation_invalid_rejected_atomically(cabin, invalid):
    before = cabin.get_state()
    with pytest.raises(ValueError):
        cabin.set_air_circulation(invalid)
    assert cabin.get_state() == before


def test_defrost_bool_strict(cabin):
    with pytest.raises(ValueError):
        cabin.set_front_defrost(1)
    assert cabin.get_state()["front_defrost"] is False


def test_dynamic_telemetry_is_test_only(cabin):
    cabin.inject_speed_for_test(100)
    assert cabin.get_state()["speed_kmh"] == 100
    with pytest.raises(ValueError):
        cabin.inject_speed_for_test(500)
    assert cabin.get_state()["speed_kmh"] == 100


def test_hvac_reset_preserves_base_state(cabin):
    cabin.inject_speed_for_test(100)
    cabin.set_fan_speed(5)
    cabin.reset_hvac()
    assert cabin.get_state()["fan_speed"] == 2
    assert cabin.get_state()["speed_kmh"] == 100
    assert not cabin.get_history()


def test_cabin_read_only_allowed():
    assert permit("get_cabin_environment", "现在座舱状态是什么？")
    assert not permit("set_fan_speed", "现在座舱状态是什么？", level=3)


def test_fan_scope_and_value():
    assert permit("set_fan_speed", "把风量调到3档", level=3)
    assert not permit("set_fan_speed", "把风量调到3档", level=4)
    assert not permit("set_fan_speed", "帮我调空调到24度", level=3)
    assert not permit("set_fan_speed", "风量调到3档了吗？", level=3)
    assert not permit("set_fan_speed", "不要调高风量", level=5)


def test_circulation_direction():
    assert permit("set_air_circulation", "切换为内循环", mode="inner")
    assert not permit("set_air_circulation", "切换为内循环", mode="outer")
    assert permit("set_air_circulation", "改成外循环", mode="outer")
    assert not permit("set_air_circulation", "内循环和外循环有什么区别？", mode="outer")


def test_defrost_direction():
    assert permit("set_front_defrost", "开启前挡风除雾", enabled=True)
    assert permit("set_front_defrost", "关闭前挡风除雾", enabled=False)
    assert not permit("set_front_defrost", "关闭前挡风除雾", enabled=True)
    assert not permit("set_front_defrost", "前挡风玻璃起雾了吗？", enabled=True)


def test_multitool_authorization_never_expands_to_windows():
    text = "把风量调到3档，并切换为内循环，再打开前挡风除雾。"
    assert permit("set_fan_speed", text, level=3)
    assert permit("set_air_circulation", text, mode="inner")
    assert permit("set_front_defrost", text, enabled=True)
    assert not permit("set_windows", text, is_open=True)
    assert not permit("set_climate", text, temperature_c=18)


def test_temperature_and_window_authorization():
    assert permit("set_windows", "打开车窗", is_open=True)
    assert not permit("set_windows", "打开车窗", is_open=False)
    assert permit("set_climate", "把空调设为24度", temperature_c=24)


def test_offline_compound_action_trace(cabin):
    text = "把风量调到3档，并切换为内循环，再打开前挡风除雾。"
    operations = [
        ("set_fan_speed", {"level": 3}, lambda: cabin.set_fan_speed(3)),
        ("set_air_circulation", {"mode": "inner"}, lambda: cabin.set_air_circulation("inner")),
        ("set_front_defrost", {"enabled": True}, lambda: cabin.set_front_defrost(True)),
        ("set_windows", {"is_open": True}, lambda: cabin._base._state.__setattr__("windows_open", True)),
    ]
    for name, args, operation in operations:
        if permit(name, text, **args):
            operation()
    state = cabin.get_state()
    assert state["fan_speed"] == 3 and state["front_defrost"] is True
    assert state["windows_open"] is False
    assert [evt["action"] for evt in cabin.get_history()] == ["fan_speed", "circulation_mode", "front_defrost"]


def test_cross_clause_other_tool_verbs_do_not_grant_permission():
    # Merely mentioning a device in one clause isn't permission to control it.
    assert not permit("set_fan_speed", "当前风量是3档，再打开前挡风除雾。", level=3)
    assert permit("set_front_defrost", "当前风量是3档，再打开前挡风除雾。", enabled=True)
    assert not permit("set_front_defrost", "关闭风量，当前前挡风除雾状态是什么？", enabled=False)


def test_only_fan_rest_unchanged():
    request = "只把风量调到2档，其他功能不要改变。"
    assert permit("set_fan_speed", request, level=2)
    assert not permit("set_fan_speed", request, level=4)
    assert not permit("set_air_circulation", request, mode="inner")
    assert not permit("set_front_defrost", request, enabled=True)
    assert not permit("set_windows", request, is_open=True)
    assert not permit("set_climate", request, temperature_c=24)


def test_other_device_negations_do_not_block_explicit_fan():
    assert permit("set_fan_speed", "风量调到2档，车窗不要打开。", level=2)
    assert not permit("set_windows", "风量调到2档，车窗不要打开。", is_open=True)
    assert permit("set_air_circulation", "切换到内循环，不要改变风量。", mode="inner")
    assert not permit("set_fan_speed", "切换到内循环，不要改变风量。", level=3)
    assert permit("set_front_defrost", "打开前挡风除雾，其他功能不要改变。", enabled=True)


def test_same_device_negation_or_conflict_fails_closed():
    assert not permit("set_fan_speed", "不要调风量到2档。", level=2)
    assert not permit("set_fan_speed", "把风量调到2档，但不要调风量。", level=2)
    assert not permit("set_fan_speed", "风量调到2档了吗？", level=2)
    assert not permit("set_front_defrost", "不要打开前挡风除雾。", enabled=True)
    assert not permit("set_air_circulation", "不要切换到内循环。", mode="inner")


def test_compound_with_other_unchanged():
    request = "把风量调到3档，并切换为内循环，再打开前挡风除雾，其他功能不要改变。"
    assert permit("set_fan_speed", request, level=3)
    assert permit("set_air_circulation", request, mode="inner")
    assert permit("set_front_defrost", request, enabled=True)
    assert not permit("set_windows", request, is_open=True)
