"""Verify the handoff from scoped user evidence to simulated execution."""
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime

from app.evaluation.trace import decode_tool_content
from app.safety.dispatch_policy import DispatchApproval, DispatchRefusal, review_dispatch
from app.safety.guard_node import execute_dispatch
from app.simulator.cabin import cabin_simulator
from app.simulator.vehicle_simulator import vehicle_simulator
from app.tools.vehicle import set_climate, set_windows

TOOLS = {tool.name: tool for tool in (set_climate, set_windows)}
NOW = 1000.0


@pytest.fixture(autouse=True)
def reset_vehicle():
    previous = vehicle_simulator.get_state()
    vehicle_simulator.reset()
    try:
        yield
    finally:
        vehicle_simulator.reset(previous)


def state_for(text, name, args):
    return {"messages": [HumanMessage(content=text, id=uuid4().hex), AIMessage(
        content="", id=uuid4().hex, tool_calls=[{"name": name, "args": args, "id": uuid4().hex}],
    )], "turn_owner": "driver"}


def execute(state, permit, *, runtime=None, when=NOW, tools=TOOLS):
    return execute_dispatch(state, runtime or Runtime(context={"user_id": "driver"}), tools,
                            [permit], clock=lambda: when)["messages"][0]


def review(state):
    return review_dispatch(state, Runtime(context={"user_id": "driver"}), TOOLS, now=NOW)[0]


def test_unrequested_action_stops_before_tool_dispatch():
    state = state_for("只把空调设为24度。", "set_climate", {"temperature_c": 22})
    refused = review(state)
    assert isinstance(refused, DispatchRefusal) and refused.reason == "TARGET_NOT_REQUESTED"

    def fail(_call):
        pytest.fail("a denied candidate reached the actuator")

    result = execute(state, refused, tools={"set_climate": SimpleNamespace(invoke=fail)})
    assert decode_tool_content(result.content)["stage"] == "dispatch_policy"
    assert result.response_metadata["dispatch_policy"]["status"] == "denied"
    assert "execution_guard" not in result.response_metadata


@pytest.mark.parametrize("text, location", [
    ("查北京南站的天气", "北京"),
    ("举例：查杭州天气。", "杭州"),
    ("我不想查杭州的天气。", "杭州"),
])
def test_service_query_requires_the_requested_scope(text, location):
    state = state_for(text, "get_weather", {"location": location})
    reviewed = review_dispatch(state, Runtime(context={"user_id": "driver"}), {"get_weather": object()}, now=NOW)
    refusal = reviewed[0]
    assert isinstance(refusal, DispatchRefusal)
    assert refusal.reason == "QUERY_NOT_REQUESTED"


@pytest.mark.parametrize("change, reason", [
    ("arguments", "DISPATCH_APPROVAL_MISMATCH"),
    ("type", "DISPATCH_APPROVAL_MISMATCH"),
    ("owner", "DISPATCH_APPROVAL_MISMATCH"),
    ("turn", "DISPATCH_APPROVAL_MISMATCH"),
    ("expiry", "DISPATCH_APPROVAL_EXPIRED"),
])
def test_guard_checks_exact_payload_scope_and_expiry(change, reason):
    state = state_for("请把座舱的目标温度设定在二十四度。", "set_climate", {"temperature_c": 24})
    permit = review(state)
    assert isinstance(permit, DispatchApproval)
    runtime = Runtime(context={"user_id": "passenger" if change == "owner" else "driver"})
    call = state["messages"][-1].tool_calls[0]
    if change == "arguments":
        call["args"]["temperature_c"] = 25
    elif change == "type":
        call["args"]["temperature_c"] = 24.0
    elif change == "turn":
        state["messages"][0].id = uuid4().hex
    result = execute(state, permit, runtime=runtime, when=permit.expires_at if change == "expiry" else NOW)
    assert decode_tool_content(result.content)["reason"] == reason
    assert result.response_metadata["execution_guard"]["status"] == "blocked"
    assert cabin_simulator.get_state()["climate_temperature_c"] == 26


def test_authorized_window_rechecks_speed_at_write():
    cabin_simulator.inject_speed_for_test(25)
    state = state_for("打开车窗", "set_windows", {"is_open": True})
    permit = review(state)
    assert isinstance(permit, DispatchApproval)
    cabin_simulator.inject_speed_for_test(100)
    result = execute(state, permit)
    assert decode_tool_content(result.content)["policy_rule"] == "WINDOW_OPEN_HIGH_SPEED"
    assert result.response_metadata["execution_guard"]["reason"] == "WINDOW_OPEN_HIGH_SPEED"
    assert cabin_simulator.get_state()["windows_open"] is False


def test_relative_target_rechecks_current_device_value():
    state = state_for("把空调调低两度", "set_climate", {"temperature_c": 24})
    state["reference_state"] = cabin_simulator.get_state()
    permit = review(state)
    assert isinstance(permit, DispatchApproval)
    vehicle_simulator.set_climate_temperature(28)
    result = execute(state, permit)
    assert decode_tool_content(result.content)["reason"] == "STALE_RELATIVE_REFERENCE"
    assert cabin_simulator.get_state()["climate_temperature_c"] == 28


def test_confirmation_is_single_use_even_with_a_new_tool_call_id():
    action = {"name": "set_climate", "args": {"temperature_c": 24}}
    origin = {"proposal_id": uuid4().hex, "expires_at": NOW + 30}
    first = state_for("好的，请按上面的建议执行", **action)
    second = state_for("好的，请按上面的建议执行", **action)
    for state in (first, second):
        state.update(confirmed_action=action, confirmation_origin=origin)
    permit = review(first)
    another_permit = review(second)
    assert isinstance(permit, DispatchApproval) and permit.expires_at == NOW + 30
    assert execute(first, permit).response_metadata["execution_guard"]["status"] == "invoked"
    vehicle_simulator.set_climate_temperature(27)
    result = execute(second, another_permit)
    assert decode_tool_content(result.content)["reason"] == "DISPATCH_APPROVAL_REPLAYED"
    assert cabin_simulator.get_state()["climate_temperature_c"] == 27
