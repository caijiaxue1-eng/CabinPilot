"""Regression coverage for the Authorization dispatch and confirmation fixes."""

import pytest
from langchain_core.messages import AIMessage

from app.simulator.vehicle_simulator import vehicle_simulator
from test_intent_funnel import ScriptedModel, isolated_cabin, make_agent, turn


@pytest.mark.parametrize("text, expected", [
    ("车里的空调给我定在二十二度，辛苦啦。", {"climate_temperature_c": 22}),
    ("把鼓风机往上拨，最后停在四挡。", {"fan_speed": 4}),
    ("窗户漏风，麻烦把它彻底关好。", {"windows_open": False}),
    ("把挡风玻璃的除霜功能开启一下。", {"front_defrost": True}),
])
def test_authorization_varied_explicit_commands_are_local(text, expected, isolated_cabin):
    vehicle_simulator.set_windows_open(True)
    agent, _ = make_agent(ScriptedModel())

    result, trace = turn(agent, text)

    assert trace.intent_layer == "rule"
    assert trace.model_requests == 0
    assert result["pending_action"] is None
    assert trace.tool_results[0].dispatch_policy["status"] == "approved"
    for name, value in expected.items():
        assert isolated_cabin.get_state()[name] == value


def test_authorization_dispatch_question_binds_only_the_proposed_target(isolated_cabin):
    model = ScriptedModel(AIMessage(content="", tool_calls=[
        {"name": "set_climate", "args": {"temperature_c": 22}, "id": "candidate-22"},
    ]))
    agent, _ = make_agent(model)

    first, trace = turn(agent, "把空调调成稳定的22度。")
    assert first["pending_action"]["action"] == {"name": "set_climate", "args": {"temperature_c": 22}}
    assert trace.tool_results[0].dispatch_policy["status"] == "clarify"
    assert trace.tool_results[0].execution_guard is None
    assert trace.policy_decision["disposition"] == "request_confirmation"
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26

    _, trace = turn(agent, "那就按上一条建议执行。", thread="other")
    assert not trace.tool_calls
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26
    _, trace = turn(agent, "那就按上一条建议执行。")
    assert trace.tool_results[0].dispatch_policy["evidence"] == "confirmed_proposal"
    assert isolated_cabin.get_state()["climate_temperature_c"] == 22
    assert len(model.requests) == 1


@pytest.mark.parametrize("text", [
    "请把脚边的空调调成稳定的24度。",
    "别把空调调成稳定的22度。",
    "请分析‘把空调调成稳定的22度’这句话。",
    "咱们就把车上的空调温度定到二十二度吧，别那么做。",
])
def test_authorization_dispatch_does_not_offer_guessed_or_negated_values(text, isolated_cabin):
    agent, _ = make_agent(ScriptedModel(AIMessage(content="", tool_calls=[
        {"name": "set_climate", "args": {"temperature_c": 22}, "id": "untrusted-22"},
    ])))
    output, trace = turn(agent, text)
    assert output["pending_action"] is None
    assert trace.tool_results[0].dispatch_policy["status"] == "denied"
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26


def test_authorization_dialogue_asks_for_unknown_fan_level_without_storing_a_guess(isolated_cabin):
    agent, _ = make_agent(ScriptedModel(AIMessage(content="", tool_calls=[
        {"name": "set_fan_speed", "args": {"level": 1}, "id": "guess-fan"},
    ])))
    output, trace = turn(agent, "把风扇调得柔和一些。")
    assert output["pending_action"] is None
    assert output["task_state"]["status"] == "waiting"
    assert trace.policy_decision["disposition"] == "clarify"
    assert "几档" in trace.final_response
    assert isolated_cabin.get_state()["fan_speed"] == 2


def test_authorization_direct_and_confirmed_open_reach_the_speed_guard(isolated_cabin):
    agent, _ = make_agent(ScriptedModel())
    isolated_cabin.inject_speed_for_test(93)
    _, direct = turn(agent, "现在请把窗户放下来。")
    assert direct.tool_results[0].execution_guard["status"] == "safety_blocked"

    isolated_cabin.inject_speed_for_test(45)
    first, _ = turn(agent, "车里有点闷。")
    assert first["pending_action"]["action"] == {"name": "set_windows", "args": {"is_open": True}}
    isolated_cabin.inject_speed_for_test(82)
    second, confirmed = turn(agent, "那就按上一条建议执行。")
    assert confirmed.tool_results[0].dispatch_policy["evidence"] == "confirmed_proposal"
    assert confirmed.tool_results[0].execution_guard["status"] == "safety_blocked"
    assert second["pending_action"] is None
    assert not isolated_cabin.get_state()["windows_open"]
