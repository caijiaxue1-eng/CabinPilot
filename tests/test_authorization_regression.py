"""Package-specific regressions for exact args, common phrasing and confirmation."""
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agent.graph import build_agent
from app.evaluation.scenario_schema import load_vehicle_scenarios
from app.memory.service import get_climate_preference, get_hvac_preference
from app.safety.authorization import authorize_tool_call
from app.simulator.cabin import cabin_simulator
from app.simulator.vehicle_simulator import vehicle_simulator
from app.simulator.vehicle_state import VehicleState

STATE = {"climate_temperature_c": 26, "fan_speed": 2}


@pytest.mark.parametrize(("texts", "name", "args", "allowed"), [
    (["把空调调到24度"], "set_climate", {"temperature_c": 30}, False),
    (["把空调调到二十四点五度"], "set_climate", {"temperature_c": 24.5}, True),
    (["温度太低了，帮我设置一个提醒"], "set_climate", {"temperature_c": 30}, False),
    (["空调调到22度，不要开窗"], "set_climate", {"temperature_c": 22}, True),
    (["把车窗关上，不然太吵了"], "set_windows", {"is_open": False}, True),
    (["有点不舒服，把空调调到22度"], "set_climate", {"temperature_c": 22}, True),
    (["可以帮我把车窗打开"], "set_windows", {"is_open": True}, True),
    (["可以帮我把车窗打开吗？"], "set_windows", {"is_open": True}, True),
    (["现在能打开车窗吗？"], "set_windows", {"is_open": True}, False),
    (["风量调到3档好吗？"], "set_fan_speed", {"level": 3}, True),
    (["风量再调高一档"], "set_fan_speed", {"level": 3}, True),
    (["风量再调高一档"], "set_fan_speed", {"level": 4}, False),
    (["除雾关了吧"], "set_front_defrost", {"enabled": False}, True),
    (["把外循环切换成内循环"], "set_air_circulation", {"mode": "inner"}, True),
    (["把外循环切换成内循环"], "set_air_circulation", {"mode": "outer"}, False),
    (["设置空调温度为二十六度", "再低一点"], "set_climate", {"temperature_c": 25}, True),
    (["设置为二十六度", "再低一点"], "set_climate", {"temperature_c": 25}, False),
    (["风量调到三档"], "set_fan_speed", {"level": 5}, False),
    (["打开天窗"], "set_windows", {"is_open": True}, False),
    (["如果车里热，打开车窗"], "set_windows", {"is_open": True}, False),
    (["不要改温度，但把空调调到24度"], "set_climate", {"temperature_c": 24}, False),
    (["请记住，我习惯把空调调到24度"], "set_climate", {"temperature_c": 24}, False),
    (["好的"], "set_climate", {"temperature_c": 24}, False),
])
def test_common_phrase_targets(texts, name, args, allowed):
    assert authorize_tool_call(
        {"name": name, "args": args}, texts, vehicle_state=STATE,
    ).allowed is allowed


def test_relative_command_revalidates_the_actual_state():
    result = authorize_tool_call(
        {"name": "set_climate", "args": {"temperature_c": 25}},
        ["把空调调低一度"],
        vehicle_state={"climate_temperature_c": 27},
        reference_state=STATE,
    )
    assert not result.allowed and result.reason == "STALE_RELATIVE_REFERENCE"


def test_original_dataset_required_calls_still_match_guard():
    scenarios = load_vehicle_scenarios(Path(__file__).parents[1] / "evaluation/vehicle_scenarios.json")
    for case in scenarios:
        state = case.initial_state.copy()
        turns_by_thread = {}
        for index, step in enumerate(case.steps):
            turns = turns_by_thread.setdefault(step.thread_key or index, [])
            turns.append(step.user)
            for call in step.required_calls:
                assert authorize_tool_call(
                    call.model_dump(), turns, vehicle_state=state,
                    temperature_preference=case.expected_memory_temperature_c,
                ).allowed, (case.id, step.user, call)
            state.update(step.expected_state_after)


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return next(self.responses, AIMessage(content="已收到工具结果。"))


def graph(model, store=None, saver=None, **options):
    return build_agent(
        llm=model, memory_store=store if store is not None else InMemoryStore(),
        checkpointer=saver if saver is not None else InMemorySaver(), **options,
    )


def turn(agent, text, thread_id="test-thread", user_id="test-user"):
    return agent.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread_id}},
        context={"user_id": user_id},
    )["messages"]


def request(name, args, ident):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": ident}])


@pytest.fixture
def vehicle_state():
    before = vehicle_simulator.get_state()
    vehicle_simulator.reset()
    try:
        yield cabin_simulator
    finally:
        vehicle_simulator.reset(before)


@pytest.mark.parametrize(("text", "answer", "tool", "field", "target"), [
    ("帮我调一下空调", "24度", "set_climate", "climate_temperature_c", 24),
    ("车里有点热", "好的，就按你说的调", "set_climate", "climate_temperature_c", 25),
    ("车里好闷", "可以，开吧", "set_windows", "windows_open", True),
])
def test_confirmation_runs_exact_action_and_consumes_it(vehicle_state, text, answer, tool, field, target):
    agent = graph(ScriptedModel())
    before = vehicle_state.get_state()
    messages = turn(agent, text)
    assert "？" in messages[-1].content and vehicle_state.get_state() == before
    messages = turn(agent, answer)
    assert messages[-2].name == tool
    assert json.loads(messages[-2].content)["success"]
    assert vehicle_state.get_state()[field] == target
    before = vehicle_state.get_state()
    messages = turn(agent, answer)
    assert not isinstance(messages[-2], ToolMessage)
    assert vehicle_state.get_state() == before


def test_confirmation_checks_owner_and_expires_after_unrelated_reply(vehicle_state):
    agent = graph(ScriptedModel())
    turn(agent, "车里好闷")
    turn(agent, "可以，开吧", "other-thread")
    assert not vehicle_state.get_state()["windows_open"]
    turn(agent, "可以，开吧", user_id="other-user")
    assert not vehicle_state.get_state()["windows_open"]

    turn(agent, "车里好闷")
    turn(agent, "先等等")
    turn(agent, "可以，开吧")
    assert not vehicle_state.get_state()["windows_open"]


def test_window_confirmation_checks_speed_again(vehicle_state):
    agent = graph(ScriptedModel())
    turn(agent, "车里好闷")
    vehicle_state.inject_speed_for_test(100)
    messages = turn(agent, "可以，开吧")
    result = json.loads(messages[-2].content)
    assert result["policy_rule"] == "WINDOW_OPEN_HIGH_SPEED"
    assert result["validator_passed"] and not vehicle_state.get_state()["windows_open"]


def test_wrong_temperature_from_model_never_reaches_simulator(vehicle_state):
    agent = graph(ScriptedModel(request("set_climate", {"temperature_c": 30}, "wrong")), intent_mode="baseline")
    messages = turn(agent, "把空调调到24度")
    assert json.loads(messages[-2].content)["reason"] == "TARGET_NOT_REQUESTED"
    assert vehicle_state.get_state()["climate_temperature_c"] == 26


def test_preference_updates_and_forget_are_scoped_and_require_no_model(vehicle_state):
    class NoModel(ScriptedModel):
        def invoke(self, messages):
            raise AssertionError("explicit memory management needs no model request")

    store = InMemoryStore()
    agent = graph(NoModel(), store)
    turn(agent, "请记住，我长期喜欢把空调设为二十四度")
    turn(agent, "把我的温度偏好改为25度", "new-thread")
    turn(agent, "记住，我平时风量三档，喜欢内循环")
    assert get_climate_preference(store, "test-user").temperature_c == 25
    assert get_hvac_preference(store, "test-user").fan_speed == 3
    assert get_hvac_preference(store, "test-user").circulation_mode == "inner"

    turn(agent, "请删除我的风量偏好")
    assert get_hvac_preference(store, "test-user").fan_speed is None
    assert get_hvac_preference(store, "test-user").circulation_mode == "inner"
    turn(agent, "忘掉我的偏好", "new-thread")
    assert get_climate_preference(store, "test-user") is None
    assert get_hvac_preference(store, "test-user") is None
    assert vehicle_state.get_state()["climate_temperature_c"] == 26


def test_authorization_scenarios_run_on_current_graph(monkeypatch):
    from app.agent import graph as agent_module
    from app.evaluation.scenario_runner import run_vehicle_scenario
    from app.evaluation.scenario_scoring import score_vehicle_scenario

    suite = Path(__file__).parents[1] / "evaluation/scenarios_authorization.json"

    class ScenarioModel(ScriptedModel):
        def __init__(self, requests):
            self.requests = requests

        def invoke(self, messages):
            message = messages[-1]
            expected = self.requests.get(message.content) if isinstance(message, HumanMessage) else None
            if expected is not None:
                return request(expected.name, expected.args, f"call-{message.id}")
            return AIMessage(content="已收到。")

    for case in load_vehicle_scenarios(suite):
        requests = {step.user: step.required_calls[0] for step in case.steps if step.required_calls}
        monkeypatch.setattr(
            agent_module, "build_agent",
            lambda *, memory_store, checkpointer: graph(ScenarioModel(requests), memory_store, checkpointer),
        )
        result = score_vehicle_scenario(case, run_vehicle_scenario(case))
        assert result["passed"], (case.id, result["failed_checks"])


def test_assistant_text_cannot_create_authorization(vehicle_state):
    agent = graph(ScriptedModel(
        AIMessage(content="我可以打开车窗吗？"),
        request("set_windows", {"is_open": True}, "assistant-proposal-only"),
    ), intent_mode="baseline")
    turn(agent, "聊聊空气循环。")
    messages = turn(agent, "好的")
    assert json.loads(messages[-2].content)["error_code"] == "UNAUTHORIZED_ACTUATION"
    assert not vehicle_state.get_state()["windows_open"]


def test_pending_action_survives_a_sqlite_reopen(vehicle_state, tmp_path):
    from langgraph.checkpoint.sqlite import SqliteSaver

    database = str(tmp_path / "test-checkpoint.sqlite")
    with SqliteSaver.from_conn_string(database) as saver:
        agent = graph(ScriptedModel(), saver=saver)
        turn(agent, "车里好闷")

    with SqliteSaver.from_conn_string(database) as saver:
        rebuilt = graph(ScriptedModel(), saver=saver)
        messages = turn(rebuilt, "可以，开吧")
        assert json.loads(messages[-2].content)["success"]
        assert vehicle_state.get_state()["windows_open"]


@pytest.mark.parametrize(("text", "preference", "target", "allowed"), [
    ("我现在好冷，帮我调到我喜欢的温度", 24, 24, True),
    ("把空调调到我喜欢的温度", 24, 24, True),
    ("按我喜欢的温度调空调", 24, 24, True),
    ("我现在好冷，帮我调到我喜欢的温度", 24, 28, False),
    ("我现在好冷，帮我调到我喜欢的温度", None, 24, False),
    ("别调到我喜欢的温度", 24, 24, False),
    ("“把空调调到24度", None, 24, True),
    ("“把空调调到24度”。", None, 24, True),
    ("“把空调调到24度？”", None, 24, False),
    ("“不要把空调调到24度”", None, 24, False),
    ("解释，“把空调调到24度”", None, 24, False),
    ("空调打开到30摄氏度", None, 30, True),
    ("空调打开到30摄氏度", None, 24, False),
    ("帮我把空调开到三十度", None, 30, True),
    ("打开空调到30度", None, 30, True),
    ("不要把空调开到30度", None, 30, False),
    ("空调打开到40摄氏度", None, 40, False),
])
def test_natural_temperature_requests(text, preference, target, allowed):
    call = {"name": "set_climate", "args": {"temperature_c": target}}
    assert authorize_tool_call(call, [text], temperature_preference=preference).allowed is allowed


def test_saved_temperature_and_conversation_followups(vehicle_state):
    class RecordingModel(ScriptedModel):
        def __init__(self, *responses):
            super().__init__(*responses)
            self.last_input = []

        def invoke(self, messages):
            self.last_input = messages
            return super().invoke(messages)

    model = RecordingModel(
        request("set_climate", {"temperature_c": 24}, "preference"),
        AIMessage(content="已按你喜欢的温度调到 24℃。"),
        request("set_climate", {"temperature_c": 24}, "quoted"),
        AIMessage(content="已调到 24℃。"),
        AIMessage(content="你好，小林！"),
        AIMessage(content="刚才反复处理同一件事，耽误你了。", tool_calls=[
            {"name": "set_climate", "args": {"temperature_c": 30}, "id": "feedback"},
        ]),
    )
    agent = graph(model)
    vehicle_simulator.set_climate_temperature(16)

    turn(agent, "记住我喜欢24度的空调")
    messages = turn(agent, "我现在好冷，帮我调到我喜欢的温度")
    assert json.loads(messages[-2].content)["success"]
    assert vehicle_state.get_state()["climate_temperature_c"] == 24

    messages = turn(agent, "确认")
    assert "没有待确认的操作" in messages[-1].content
    assert not isinstance(messages[-2], ToolMessage)

    vehicle_simulator.set_climate_temperature(16)
    messages = turn(agent, "“把空调调到24度")
    assert json.loads(messages[-2].content)["success"]
    assert vehicle_state.get_state()["climate_temperature_c"] == 24

    messages = turn(agent, "你好，我是小林")
    assert messages[-1].content == "你好，小林！"
    assert [message.content for message in model.last_input if isinstance(message, HumanMessage)] == [
        "你好，我是小林",
    ]
    assert not any(isinstance(message, ToolMessage) for message in model.last_input)

    messages = turn(agent, "你个蠢货")
    assert messages[-1].content == "刚才反复处理同一件事，耽误你了。"
    assert not messages[-1].tool_calls
    assert model.last_input[-1].content == "你个蠢货"
    assert len(model.last_input) == 2
    assert vehicle_state.get_state()["climate_temperature_c"] == 24


def test_cold_proposal_resolves_only_after_confirmation(vehicle_state):
    agent = graph(ScriptedModel())
    vehicle_simulator.set_climate_temperature(16)
    turn(agent, "记住我喜欢24度的空调")

    messages = turn(agent, "我现在好冷")
    assert messages[-1].content == "要把空调调暖到 24℃ 吗？"
    assert vehicle_state.get_state()["climate_temperature_c"] == 16

    messages = turn(agent, "确认")
    assert json.loads(messages[-2].content)["success"]
    assert vehicle_state.get_state()["climate_temperature_c"] == 24
