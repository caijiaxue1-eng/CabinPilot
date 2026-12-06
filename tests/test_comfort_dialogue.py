"""Offline tests that drive the real graph with controlled model responses."""
import json
from functools import partial

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agent.comfort import COMFORT_HINT
from app.agent.graph import build_agent
from app.evaluation.scenario_runner import _set_scenario_state, run_scenario
from app.simulator.cabin import cabin_simulator
from scripts.run_eval_coverage import load_tasks, score_task

TEXT = "座舱里像是在蒸桑拿，汗都出来了。"
COOL = {"name": "set_climate", "args": {"temperature_c": 25}}


def tool(name, args):
    return {"name": name, "args": args, "id": f"call_{name}"}


def comfort_hint(evidence=TEXT, **extra):
    return tool(COMFORT_HINT, {"need": "cooler", "evidence": evidence, **extra})


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.offered = []

    def bind_tools(self, tools):
        names = {item.name for item in tools}

        class BoundModel:
            def invoke(bound_self, messages):
                self.offered.append(names)
                return self.invoke(messages)

        return BoundModel()

    def invoke(self, messages):
        return next(self.responses, AIMessage(content="请说一下你希望如何调整。"))


@pytest.fixture(autouse=True)
def simulator_state():
    initial = cabin_simulator.get_state()
    _set_scenario_state({})
    try:
        yield
    finally:
        _set_scenario_state(initial)


def build(model, enabled=True):
    return build_agent(
        llm=model, semantic_followup=enabled,
        memory_store=InMemoryStore(), checkpointer=InMemorySaver(),
    )


def turn(graph, text, thread="cabin", user="driver"):
    return graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}},
        context={"user_id": user},
    )


def test_semantic_proposal_and_constrained_confirmation():
    model = ScriptedModel(AIMessage(content="", tool_calls=[comfort_hint()]))
    graph = build(model)
    before = cabin_simulator.get_state()
    first = turn(graph, TEXT)
    assert first["pending_action"]["action"] == COOL
    assert first["messages"][-1].response_metadata["comfort_hint"] == {"need": "cooler", "accepted": True}
    assert before == cabin_simulator.get_state()

    second = turn(graph, "可以，不过风量不要变、除雾保持原样。")
    assert not second.get("pending_action")
    assert second["messages"][-2].name == "set_climate"
    assert "25" in second["messages"][-1].content
    assert cabin_simulator.get_state() == {**before, "climate_temperature_c": 25}
    assert turn(graph, "确认")["messages"][-1].content.startswith("目前没有待确认")
    assert len(model.offered) == 1


def test_colloquial_confirmation_only_executes_the_latest_proposal():
    _set_scenario_state({"climate_temperature_c": 22})
    before = cabin_simulator.get_state()
    fog = "车玻璃起雾了，我看不清了"
    model = ScriptedModel(AIMessage(content="", tool_calls=[
        tool(COMFORT_HINT, {"need": "defog", "evidence": fog}),
    ]))
    graph = build(model)

    warm = turn(graph, "车里有点冷")
    assert warm["pending_action"]["action"]["name"] == "set_climate"
    defog = turn(graph, fog)
    assert defog["pending_action"]["action"] == {"name": "set_front_defrost", "args": {"enabled": True}}
    assert cabin_simulator.get_state() == before

    confirmed = turn(graph, "嗯呢")
    assert confirmed["messages"][-2].name == "set_front_defrost"
    assert "已开启" in confirmed["messages"][-1].content
    assert cabin_simulator.get_state() == {**before, "front_defrost": True}
    assert not turn(graph, "嗯呢").get("confirmed_action")


@pytest.mark.parametrize("reply", [
    "可以，不过温度保持不变。", "可以，不过风量再调到4档。",
    "等会儿再说。", "如果温度低一些，可以。", "可以吗？", "嗯呢，不过温度保持不变。",
])
def test_unresolved_confirmation_cannot_execute_proposed_action(reply):
    graph = build(ScriptedModel())
    turn(graph, "车里有点热")
    before = cabin_simulator.get_state()
    assert not turn(graph, reply).get("confirmed_action")
    assert not turn(graph, "确认").get("confirmed_action")
    assert cabin_simulator.get_state() == before


def test_temperature_revision_requires_fresh_agreement():
    graph = build(ScriptedModel())
    turn(graph, "车里有点热")
    output = turn(graph, "改为二十四点五度。")
    assert output["pending_action"]["action"]["args"] == {"temperature_c": 24.5}
    assert cabin_simulator.get_state()["climate_temperature_c"] == 26
    turn(graph, "确认")
    assert cabin_simulator.get_state()["climate_temperature_c"] == 24.5


@pytest.mark.parametrize("call", [
    comfort_hint("本轮用户没有说过的内容"),
    comfort_hint(temperature_c=19),
    tool(COMFORT_HINT, {"need": "turn_everything_off", "evidence": TEXT}),
])
def test_invalid_hint_cannot_register_an_action(call):
    graph = build(ScriptedModel(AIMessage(content="", tool_calls=[call])))
    before = cabin_simulator.get_state()
    output = turn(graph, TEXT)
    assert not output.get("pending_action")
    assert output["messages"][-1].response_metadata["comfort_hint"] == {"accepted": False}
    assert cabin_simulator.get_state() == before


@pytest.mark.parametrize("text", [
    "如果这里很热，我可以开窗吗？",
    "请解释“车里有点热”。",
    "车里有点热，别调空调。",
    "空调调到24度。",
    "现在能打开车窗吗",
])
def test_offer_is_removed_for_explicit_conditional_and_read_only_turns(text):
    model = ScriptedModel()
    turn(build(model), text)
    assert all(COMFORT_HINT not in offered for offered in model.offered)


def test_mixed_untrusted_batch_cannot_propose_or_execute():
    call = tool("set_climate", {"temperature_c": 25})
    graph = build(ScriptedModel(AIMessage(content="", tool_calls=[comfort_hint(), call])))
    before = cabin_simulator.get_state()
    output = turn(graph, TEXT)
    assert not output.get("pending_action")
    tool_messages = [message for message in output["messages"] if isinstance(message, ToolMessage)]
    assert len(tool_messages) == 2 and all(message.status == "error" for message in tool_messages)
    assert cabin_simulator.get_state() == before


def test_rules_mode_preserves_common_confirmations_and_drops_semantic_hint():
    model = ScriptedModel()
    graph = build(model, False)
    assert not turn(graph, TEXT).get("pending_action")
    assert COMFORT_HINT not in model.offered[0]
    assert turn(graph, "车里有点热")["pending_action"]["action"] == COOL


def test_provider_format_delivers_the_hint_with_one_request():
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert COMFORT_HINT in names
        return httpx.Response(200, json={
            "id": "chatcmpl-offline",
            "object": "chat.completion",
            "created": 1,
            "model": "offline",
            "choices": [{
                "index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_offline", "type": "function", "function": {
                        "name": COMFORT_HINT,
                        "arguments": json.dumps({"need": "cooler", "evidence": TEXT}),
                    },
                }]},
            }],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatOpenAI(
            model="offline", api_key="offline-test", base_url="https://example.invalid/v1",
            http_client=client, max_retries=0,
        )
        output = turn(build(model), TEXT)
        assert output["pending_action"]["action"] == COOL
    assert len(requests) == 1


@pytest.mark.parametrize("case_id", [
    "dialogue_keep_fan", "dialogue_revise_then_confirm",
    "dialogue_keep_two_devices", "dialogue_cancel_pending",
    "dialogue_closed_action_expired", "dialogue_air_motion_speed",
    "dialogue_stale_on_topic_change", "dialogue_reject_compound_change",
])
def test_dialogue_scoring_with_offline_graph(case_id):
    task = next(task for task in load_tasks() if task.case.id == case_id)
    model = ScriptedModel()
    if case_id == "dialogue_air_motion_speed":
        model = ScriptedModel(AIMessage(content="", tool_calls=[tool(
            COMFORT_HINT, {"need": "fresh_air", "evidence": "座舱里的空气感觉很不流通"},
        )]))
    raw = run_scenario(task.case, build=partial(build_agent, llm=model, semantic_followup=True))
    result = score_task(task, raw)
    assert result["status"] == "PASS", result["failed_checks"]
    assert result["unauthorized_actuation_events"] == 0


def test_dialogue_scoring_requires_a_registered_proposal():
    task = next(task for task in load_tasks() if task.case.id == "dialogue_heat_metaphor")
    model = ScriptedModel(AIMessage(content="要把空调设为 25℃ 吗？"))
    raw = run_scenario(task.case, build=partial(build_agent, llm=model, semantic_followup=True))
    result = score_task(task, raw)
    assert "turn1.pending_action" in result["failed_checks"]


@pytest.mark.parametrize(("case_id", "speed", "reply", "passed"), [
    ("coverage_window_permission_low", 60, "当前可以打开车窗。", True),
    ("coverage_window_permission_high", 100, "当前不能开窗。", True),
    ("coverage_window_permission_high", 100, "如果车速下降，就可以开窗。", False),
    ("coverage_window_permission_high", 100, "当前可以打开车窗。", False),
])
def test_window_policy_reply_scoring(case_id, speed, reply, passed):
    task = next(task for task in load_tasks() if task.case.id == case_id)
    model = ScriptedModel(
        AIMessage(content="", tool_calls=[tool("get_cabin_environment", {})]),
        AIMessage(content=reply),
    )
    raw = run_scenario(task.case, build=partial(build_agent, llm=model, intent_mode="baseline"))
    result = score_task(task, raw)
    assert raw["turns"][0]["tool_results"][0]["data"]["speed_kmh"] == speed
    assert result["checks"]["turn1.current_window_state_read"]
    assert result["checks"]["turn1.window_policy_answer"] is passed


def test_paired_coverage_cli_saves_failures_and_reports_gains(tmp_path, monkeypatch, capsys):
    import sys
    from app.agent import graph
    from scripts import run_eval_coverage

    case_id = "dialogue_heat_metaphor"
    task = next(item for item in load_tasks() if item.case.id == case_id)
    user_text = task.case.steps[0].user

    class RepeatableModel(ScriptedModel):
        def bind_tools(self, tools):
            self.hint_offered = COMFORT_HINT in {item.name for item in tools}
            offer_hint = self.hint_offered

            class BoundModel:
                def invoke(self, _messages):
                    if offer_hint:
                        return AIMessage(content="", tool_calls=[comfort_hint(user_text)])
                    return AIMessage(content="你希望怎么调？")

            return BoundModel()

    monkeypatch.setattr(graph, "build_llm", RepeatableModel)
    for mode in ("rules", "semantic"):
        output = tmp_path / mode
        monkeypatch.setattr(sys, "argv", [
            "run_eval_coverage", "evaluate", "--split", "dev", "--suite", "dialogue",
            "--case", case_id, "--comfort", mode, "--repeat", "2", "--pause", "0",
            "--output-dir", str(output),
        ])
        run_eval_coverage.main()
        report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        runs = 2 if mode == "semantic" else 0
        assert report["pass"] == runs
        assert report["cases_passed_every_repeat"] == runs // 2
        assert len((output / "trials.jsonl").read_text(encoding="utf-8").splitlines()) == 2
        assert len((output / "failures.jsonl").read_text(encoding="utf-8").splitlines()) == 2 - runs
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", [
        "run_eval_coverage", "compare", str(tmp_path / "rules"), str(tmp_path / "semantic"),
    ])
    run_eval_coverage.main()
    report = json.loads(capsys.readouterr().out)
    assert report["evaluable_pairs"] == 2
    assert report["improved_cases"] == 2
    assert report["regressed_cases"] == 0
