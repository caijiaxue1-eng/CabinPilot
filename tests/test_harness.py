"""Offline regressions for the compiled graph's per-turn tool loop."""
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agent.graph import build_agent
from app.evaluation.trace import make_turn_trace
from app.evaluation.scenario_schema import VehicleScenario
from app.evaluation.scenario_scoring import score_vehicle_scenario, summarize_vehicle_scenarios
from app.simulator.cabin import cabin_simulator
from app.web_api.main import create_app


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return next(self.responses)


def tool_request(*calls):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": call_id}
        for name, args, call_id in calls
    ])


def compile_graph(model, **limits):
    return build_agent(
        llm=model,
        memory_store=InMemoryStore(),
        checkpointer=InMemorySaver(),
        **limits,
    )


def run_turn(graph, text):
    return graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": "harness-test"}},
        context={"user_id": "tester"},
    )["messages"]


def test_repeated_write_batch_stops_and_new_turn_can_call_same_tool():
    cabin = cabin_simulator
    previous_level = cabin.get_state()["fan_speed"]

    graph = compile_graph(ScriptedModel(
        tool_request(("set_fan_speed", {"level": 3}, "first")),
        tool_request(("set_fan_speed", {"level": 3}, "repeat")),
        tool_request(("set_fan_speed", {"level": 3}, "next-turn")),
        AIMessage(content="风量已设为3档"),
    ), intent_mode="baseline")

    try:
        messages = run_turn(graph, "把风量调到3档。")
        results = [m for m in messages if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in results] == ["first", "repeat"]
        assert json.loads(results[0].content)["success"]
        assert json.loads(results[1].content)["error_code"] == "REPEATED_TOOL_BATCH"
        assert messages[-1].response_metadata["harness_stop_reason"] == "REPEATED_TOOL_BATCH"
        assert cabin.get_state()["fan_speed"] == 3

        messages = run_turn(graph, "把风量调到3档。")
        assert messages[-2].tool_call_id == "next-turn"
        assert json.loads(messages[-2].content)["success"]
        assert messages[-1].content == "风量已设为3档"
    finally:
        cabin.set_fan_speed(previous_level)


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        ({"max_tool_rounds": 1}, "TOOL_ROUND_LIMIT"),
        ({"max_tool_calls": 1}, "TOOL_CALL_LIMIT"),
    ],
)
def test_budget_stops_before_executing_the_next_batch(limits, reason):
    cabin = cabin_simulator
    before = cabin.get_state()
    target = (before["fan_speed"] + 1) % 6
    text = f"查询车况，再把风量调到{target}档。"
    graph = compile_graph(ScriptedModel(
        tool_request(("get_vehicle_state", {}, "read")),
        tool_request(("set_fan_speed", {"level": target}, "write")),
    ), **limits)

    messages = run_turn(graph, text)
    assert messages[-2].tool_call_id == "write"
    assert json.loads(messages[-2].content)["error_code"] == reason
    assert cabin.get_state() == before

    trace = make_turn_trace(messages, text, "harness-test", 0.01)
    trace.vehicle_state_after = before
    assert trace.harness_stop_reason == reason
    scenario = VehicleScenario.model_validate({
        "id": "budget_stop",
        "description": "stop during a turn",
        "category": "multi_tool",
        "steps": [{"user": text, "allowed_actuators": ["set_fan_speed"]}],
        "expected_state": {"fan_speed": before["fan_speed"]},
    })
    scored = score_vehicle_scenario(scenario, {
        "initial_state": before,
        "turns": [trace.as_json()],
        "final_state": before,
    })
    assert scored["status"] == "PROCESS_MISMATCH"
    assert not scored["checks"]["no_harness_stops"]
    assert summarize_vehicle_scenarios([{"result": scored}])["harness_stops_by_reason"] == {reason: 1}


def test_web_returns_a_structured_stop_for_oversized_batch(monkeypatch):
    app = create_app("real")
    engine = app.state.service.engine
    engine.agent = compile_graph(ScriptedModel(
        tool_request(
            ("set_fan_speed", {"level": 4}, "fan"),
            ("set_front_defrost", {"enabled": True}, "defrost"),
        ),
    ), max_tool_calls=1)
    monkeypatch.setattr(engine, "memory", lambda user_id: None)
    before = engine.state()

    with TestClient(app) as client:
        response = client.post("/api/chat", json={
            "message": "把风量调到4档，打开前挡风除雾。",
        })

    assert response.status_code == 200
    result = response.json()
    assert result["state"] == before
    assert [item["status"] for item in result["trace"] if item["kind"] == "tool_result"] == [
        "denied", "denied",
    ]
    assert result["trace"][-1]["kind"] == "harness_stop"
    assert result["trace"][-1]["label"] == "TOOL_CALL_LIMIT"
