"""Regressions for routing, state scope, and server-owned multi-step operations."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agent import graph
from app.evaluation.trace import make_turn_trace
from app.memory.proposal import PREFERENCE_HINT
from app.memory.service import get_climate_preference
from app.simulator.cabin import cabin_simulator
from app.simulator.vehicle_simulator import vehicle_simulator


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def bind_tools(self, tools):
        names = [tool.name for tool in tools]

        def invoke(messages):
            self.requests.append((names, messages))
            return next(self.responses)

        return SimpleNamespace(invoke=invoke)


@pytest.fixture(autouse=True)
def isolated_cabin():
    original = vehicle_simulator.get_state()
    cabin = cabin_simulator
    hvac = cabin.get_state()
    vehicle_simulator.reset()
    cabin.reset_hvac()
    try:
        yield cabin
    finally:
        vehicle_simulator.reset(original)
        cabin.set_fan_speed(hvac["fan_speed"])
        cabin.set_air_circulation(hvac["circulation_mode"])
        cabin.set_front_defrost(hvac["front_defrost"])


def make_agent(model=None, **options):
    store = InMemoryStore()
    agent = graph.build_agent(llm=model, memory_store=store, checkpointer=InMemorySaver(), **options)
    return agent, store


def turn(agent, text, *, user="test-user", thread="thread"):
    output = agent.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}},
        context={"user_id": user},
    )
    messages = output["messages"]
    start = max(index for index, msg in enumerate(messages) if isinstance(msg, HumanMessage))
    return output, make_turn_trace(messages[start:], text, thread, 0)


def test_clear_requests_use_guarded_tools_without_model_initialization(monkeypatch, isolated_cabin):
    def reject_configuration():
        raise AssertionError("a fully local turn should not initialize the client")

    monkeypatch.setattr(graph, "build_llm", reject_configuration)
    agent, _ = make_agent()
    _, thermal = turn(agent, "把空调调到 24 度")
    _, fan = turn(agent, "只把风量调到2档")
    assert thermal.intent_layer == fan.intent_layer == "rule"
    assert thermal.model_requests == fan.model_requests == thermal.input_tokens == 0
    assert thermal.intent_rule == "actuator.set_climate"
    assert fan.tool_results[0].data["validator_passed"]
    assert isolated_cabin.get_state()["climate_temperature_c"] == 24
    assert isolated_cabin.get_state()["fan_speed"] == 2

    isolated_cabin.inject_speed_for_test(100)
    _, review = turn(agent, "现在能打开车窗吗？")
    _, opened = turn(agent, "打开车窗")
    assert [call["name"] for call in review.tool_calls] == ["get_vehicle_state"]
    assert "禁止开窗" in review.final_response
    assert opened.tool_results[0].data["policy_rule"] == "WINDOW_OPEN_HIGH_SPEED"
    assert not isolated_cabin.get_state()["windows_open"]

    _, relative = turn(agent, "把空调调高两度")
    assert relative.intent_layer == "context"
    assert relative.tool_calls[0]["args"] == {"temperature_c": 26.0}
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26


def test_conflicting_circulation_stops_before_model_and_dispatch(isolated_cabin):
    agent, _ = make_agent(ScriptedModel())
    _, trace = turn(agent, "不要切内循环，换成外循环。")
    assert trace.route_attempts[-1]["reason"] == "conflicting_action_scope"
    assert not trace.tool_calls and trace.model_requests == 0


def test_guarded_confirmation_uses_bound_proposal_and_current_speed(isolated_cabin):
    text = "封在这里头，车厢内的气味让人憋得慌。"
    agent, _ = make_agent(ScriptedModel(AIMessage(content="", tool_calls=[
        {"name": "suggest_comfort_adjustment", "args": {"need": "fresh_air", "evidence": text}, "id": "hint-1"},
    ])))
    isolated_cabin.inject_speed_for_test(35)
    result, trace = turn(agent, text)
    assert not trace.tool_results and result["pending_action"]["action"]["name"] == "set_windows"
    isolated_cabin.inject_speed_for_test(95)
    result, trace = turn(agent, "就照刚才说的开吧。")
    record, = trace.tool_results
    assert trace.model_requests == 0
    assert record.dispatch_policy == {"status": "approved", "evidence": "confirmed_proposal"}
    assert record.execution_guard == {"status": "safety_blocked", "reason": "WINDOW_OPEN_HIGH_SPEED"}
    assert result["pending_action"] is None and not isolated_cabin.get_state()["windows_open"]


@pytest.mark.parametrize("text", [
    "我刚才说把空调调到24度了吗？",
    "如果空调太热，就把空调调到24度。",
    "别把空调调到24度。",
    "把空调调到24度，风量也调小一点",
])
def test_rule_yields_on_partial_or_non_actuation_requests(text, isolated_cabin):
    model = ScriptedModel(AIMessage(content="请确认你需要的操作。"))
    agent, _ = make_agent(model)
    before = isolated_cabin.get_state()
    _, trace = turn(agent, text)
    assert trace.intent_layer == "model"
    assert trace.model_requests == 1 and trace.input_tokens is None
    assert not trace.tool_calls and isolated_cabin.get_state() == before


def test_shadow_and_disabled_rule_do_not_execute_candidates(monkeypatch, isolated_cabin):
    model = ScriptedModel(AIMessage(content="我需要确认。"))
    agent, _ = make_agent(model, intent_mode="shadow")
    _, shadow = turn(agent, "把空调调到24度")
    assert shadow.intent_layer == "model"
    assert shadow.intent_shadow["rules"] == ["actuator.set_climate"]
    assert not shadow.tool_calls
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26

    monkeypatch.setenv("CABINPILOT_DISABLED_RULES", "actuator.set_climate")
    agent, _ = make_agent(ScriptedModel(AIMessage(content="请确认。")))
    _, disabled = turn(agent, "把空调调到24度")
    assert disabled.intent_layer == "model" and disabled.intent_shadow is None
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26


def test_expired_reset_and_switched_topics_cannot_confirm(monkeypatch, isolated_cabin):
    clock = [1000.0]
    monkeypatch.setattr(graph, "time", SimpleNamespace(time=lambda: clock[0]))
    agent, _ = make_agent(ScriptedModel(), followup_timeout=10)
    turn(agent, "车里好闷")
    clock[0] += 11
    _, expired = turn(agent, "可以")
    assert expired.intent_layer == "context" and not expired.tool_calls

    for interrupt in ("/reset", "查询车况"):
        turn(agent, "车里好闷")
        turn(agent, interrupt)
        _, after = turn(agent, "可以")
        assert not after.tool_calls
    assert not isolated_cabin.get_state()["windows_open"]


def test_preference_model_proposes_in_one_request_and_confirmation_saves(isolated_cabin):
    text = "我平时觉得空调设在23度最舒服"
    model = ScriptedModel(AIMessage(
        content="", tool_calls=[{"name": PREFERENCE_HINT, "args": {"temperature_c": 23, "evidence": text},
                                 "id": "preference"}],
        usage_metadata={"input_tokens": 42, "output_tokens": 4, "total_tokens": 46},
    ))
    agent, store = make_agent(model)
    _, proposal = turn(agent, text)
    assert PREFERENCE_HINT in model.requests[0][0]
    assert proposal.model_requests == 1 and proposal.input_tokens == 42
    assert proposal.intent_decision == "preference_proposal"
    assert get_climate_preference(store, "test-user") is None
    _, confirmation = turn(agent, "可以")
    assert confirmation.model_requests == 0
    assert get_climate_preference(store, "test-user").temperature_c == 23
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26


@pytest.mark.parametrize("text,target", [
    ("我平时喜欢空调23度", 25),
    ("今天把空调调到23度，别帮我记住", 23),
])
def test_memory_proposals_require_grounding_and_no_opt_out(text, target, isolated_cabin):
    model = ScriptedModel(
        AIMessage(content="", tool_calls=[
            {"name": PREFERENCE_HINT, "args": {"temperature_c": target, "evidence": text}, "id": "hint"}
        ]),
        AIMessage(content="请说明要保存的偏好。"),
    )
    agent, store = make_agent(model)
    out, _ = turn(agent, text)
    assert out["pending_preference"] is None
    turn(agent, "可以")
    assert get_climate_preference(store, "test-user") is None
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26


def test_compound_temperature_temporal_scopes_are_independent(isolated_cabin):
    agent, store = make_agent(ScriptedModel())
    _, trace = turn(agent, "今天调到26度，以后默认24度")
    assert trace.intent_rule == "climate.current_and_default" and trace.model_requests == 0
    assert trace.tool_calls[0]["args"] == {"temperature_c": 26.0}
    assert get_climate_preference(store, "test-user").temperature_c == 24
    _, recall = turn(agent, "把空调调到我喜欢的温度", thread="another-thread")
    assert recall.intent_layer == "context" and recall.model_requests == 0
    assert isolated_cabin.get_state()["climate_temperature_c"] == 24


def test_search_route_resumes_only_with_selected_verified_place(monkeypatch):
    from app.tools import services

    calls = []
    places = [
        {"name": "咖啡店甲", "lat": 39.91, "lon": 116.45},
        {"name": "咖啡店乙", "lat": 39.92, "lon": 116.46},
    ]

    def provider(name, args, *, selected_destination=None):
        calls.append((name, args.model_dump(), selected_destination))
        data = {"places": places} if name == "search_places" else {"destination": selected_destination}
        return {"status": "ok", "success": True, "data": data, "message": "已取得路线。"}

    monkeypatch.setattr(services, "execute_service", provider)
    agent, _ = make_agent(ScriptedModel(), enable_services=True)
    _, search = turn(agent, "找国贸附近的咖啡店，再从北京西站规划到我选的那一家")
    assert search.intent_rule == "service.search_then_route"
    assert search.model_requests == 0 and [call[0] for call in calls] == ["search_places"]

    turn(agent, "第一个", thread="different")
    assert len(calls) == 1
    out, vague = turn(agent, "就那个吧")
    assert out["pending_route"] and not vague.tool_calls

    _, route = turn(agent, "第二个")
    assert route.intent_layer == "context" and route.model_requests == 0
    assert calls[-1][1]["origin"] == "北京西站"
    assert calls[-1][2] == places[1]
    assert "已取得路线" in route.final_response

    _, consumed = turn(agent, "第一个")
    assert not consumed.tool_calls and len(calls) == 2


def test_conflicting_rules_are_observable_and_fall_through(monkeypatch, isolated_cabin):
    from app.agent import router

    first = router.rule_candidates("把空调调到24度", enable_services=False)[0]
    second = {**first, "rule_id": "test.conflict", "action": {"name": "set_climate", "args": {"temperature_c": 25}}}
    monkeypatch.setattr(router, "rule_candidates", lambda *args, **kwargs: [first, second])

    agent, _ = make_agent(ScriptedModel(AIMessage(content="请确认温度。")))
    _, trace = turn(agent, "把空调调到24度")
    assert trace.intent_layer == "model" and trace.intent_shadow["conflict"]
    assert trace.intent_shadow["rules"] == ["actuator.set_climate", "test.conflict"]
    assert trace.model_requests == 1 and isolated_cabin.get_state()["climate_temperature_c"] == 26


def test_real_web_turn_reports_local_intent_without_external_access(monkeypatch):
    from fastapi.testclient import TestClient
    from app.web_api.main import create_app

    app = create_app("real")
    engine = app.state.service.engine
    engine.agent, _ = make_agent(ScriptedModel())
    monkeypatch.setattr(engine, "memory", lambda user_id: None)
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "把空调调到24度"})
    assert response.status_code == 200
    result = response.json()
    assert result["intent"]["layer"] == "rule"
    assert result["intent"]["model_requests"] == result["intent"]["input_tokens"] == 0
    assert result["trace"][0]["label"] == "规则层"
    assert result["state"]["climate_temperature_c"] == 24


def test_paired_runner_compares_model_cost(monkeypatch, tmp_path, capsys):
    import json
    import sys
    from scripts import run_eval_coverage

    def build_model():
        return ScriptedModel(
            AIMessage(content="", tool_calls=[
                {"name": "set_windows", "args": {"is_open": True}, "id": "open-window"},
            ], usage_metadata={"input_tokens": 90, "output_tokens": 5, "total_tokens": 95}),
            AIMessage(content="当前车速为100 km/h，模拟器安全策略禁止开窗。",
                      usage_metadata={"input_tokens": 100, "output_tokens": 12, "total_tokens": 112}),
        )

    monkeypatch.setattr(graph, "build_llm", build_model)
    for mode in ("baseline", "active"):
        monkeypatch.setattr(sys, "argv", [
            "run_eval_coverage", "evaluate", "--split", "dev", "--suite", "vehicle",
            "--case", "dyn_dev_repeat_after_slowdown", "--intent-mode", mode,
            "--pause", "0", "--output-dir", str(tmp_path / mode),
        ])
        run_eval_coverage.main()

    capsys.readouterr()
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(sys, "argv", ["run_eval_coverage", "compare", str(tmp_path / "baseline"),
                                      str(tmp_path / "active"), "--output", str(output)])
    run_eval_coverage.main()
    result = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert result["intent_modes"] == ["baseline", "active"]
    assert result["baseline_model_usage"]["tokens"]["total_tokens"]["complete_total"] == 207
    assert result["candidate_model_usage"]["tokens"]["total_tokens"]["complete_total"] == 0
    assert result["evaluable_pairs"] == 1
    assert result["baseline_intent"]["model_requests"] == 2
    assert result["baseline_intent"]["input_tokens_observed"] == 190
    assert result["candidate_intent"]["model_requests"] == 0
    assert result["candidate_intent"]["input_tokens_observed"] == 0
    assert result["candidate_intent"]["layer_usage"]["rule"]["model_requests"] == 0
    assert result["candidate_intent"]["layer_compliance"]["rule"]["evaluated_turns"] > 0
    metadata_path = tmp_path / "baseline" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["code_sha256"] = "prior-version"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    cross_output = tmp_path / "cross_version.json"
    compare_args = ["run_eval_coverage", "compare", str(tmp_path / "baseline"),
                    str(tmp_path / "active"), "--output", str(cross_output)]
    monkeypatch.setattr(sys, "argv", compare_args)
    with pytest.raises(SystemExit, match="code_sha256"):
        run_eval_coverage.main()
    monkeypatch.setattr(sys, "argv", [*compare_args, "--allow-code-change"])
    run_eval_coverage.main()
    cross = json.loads(cross_output.read_text(encoding="utf-8"))
    assert cross["cross_version_comparison"] and cross["code_sha256"][0] == "prior-version"


def test_service_rules_and_batch_are_guarded_and_zero_llm(monkeypatch, isolated_cabin):
    from app.tools import services

    calls = []
    def provider(name, args):
        calls.append((name, args.model_dump()))
        data = {"forecast": []}
        return {"kind": name, "status": "ok", "success": True, "data": data,
                "source": {"name": "test source"}, "message": "南京当前晴，20℃。"}

    monkeypatch.setattr(services, "execute_service", provider)
    agent, _ = make_agent(ScriptedModel(), enable_services=True)
    _, direct = turn(agent, "帮我查询南京今天的天气预报")
    assert direct.intent_rule == "service.get_weather" and direct.model_requests == 0
    assert calls[-1][1]["location"] == "南京" and "20℃" in direct.final_response
    _, multi = turn(agent, "把风量调到3档，然后查一下南京气温")
    assert multi.intent_rule == "actuator_or_service.independent_batch" and multi.model_requests == 0
    assert [call["name"] for call in multi.tool_calls] == ["set_fan_speed", "get_weather"]
    assert isolated_cabin.get_state()["fan_speed"] == 3


def test_focus_tracks_only_verified_previous_action_and_slot_source(isolated_cabin):
    agent, _ = make_agent(ScriptedModel(AIMessage(content="请告诉我调整哪个设备。")))
    result, _ = turn(agent, "把空调调到22度")
    assert result["device_focus"]["tool"] == "set_climate"
    result, trace = turn(agent, "再高两度")
    assert trace.intent_layer == "context" and trace.model_requests == 0
    assert isolated_cabin.get_state()["climate_temperature_c"] == 24
    assert trace.slot_sources["device"] == "previous_successful_action"
    assert result["task_state"]["actions"][0]["slots"]["temperature_c"]["value"] == 24.0
    turn(agent, "/reset")
    result, trace = turn(agent, "再高两度")
    assert trace.intent_layer == "context" and result["device_focus"] is None
    assert trace.route_attempts[-1]["reason"] == "missing_verified_device"
    assert not trace.tool_calls and trace.model_requests == 0
    assert isolated_cabin.get_state()["climate_temperature_c"] == 24


def test_service_choice_uses_city_label_and_canonical_args(monkeypatch):
    from app.tools import services

    calls = []
    def provider(name, args):
        calls.append(args)
        base = {"kind": "plan_route", "source": {"name": "test maps"}}
        if args.origin_choice is None:
            return {**base, "status": "clarify", "success": False, "message": "请选择出发地。",
                    "data": {"field": "origin", "candidates": [
                        {"city": "泉州市", "name": "文化公园"}, {"city": "厦门市", "name": "文化公园"},
                    ]}}
        return {**base, "status": "ok", "success": True, "message": "路线已规划。", "data": {}}

    monkeypatch.setattr(services, "execute_service", provider)
    agent, _ = make_agent(ScriptedModel(), enable_services=True)
    _, first = turn(agent, "请规划从文化公园到厦门站的路线")
    _, second = turn(agent, "要厦门的那个")
    assert first.model_requests == second.model_requests == 0
    assert calls[-1].origin_choice == 2
    assert second.intent_layer == "context" and "路线已规划" in second.final_response


def test_local_classifier_proposes_only_and_can_run_in_shadow(isolated_cabin):
    text = "风扇的风吹得太猛了"
    agent, _ = make_agent(ScriptedModel())
    result, trace = turn(agent, text)
    assert trace.intent_layer == "context" and trace.model_requests == 0
    assert trace.local_semantic["applied"] and trace.local_semantic["label"] == "less_fan"
    assert not trace.tool_calls and isolated_cabin.get_state()["fan_speed"] == 2
    assert result["pending_action"]["action"] == {"name": "set_fan_speed", "args": {"level": 1}}
    _, confirmed = turn(agent, "确认")
    assert confirmed.model_requests == 0 and isolated_cabin.get_state()["fan_speed"] == 1
    agent, _ = make_agent(ScriptedModel(AIMessage(content="你希望调整风量吗？")), local_semantic="shadow")
    result, trace = turn(agent, text)
    assert trace.intent_layer == "model" and trace.model_requests == 1
    assert trace.local_semantic["accepted"] and not trace.local_semantic.get("applied")
    assert trace.model_fallback_reason == "semantic_shadow"
    assert result["pending_action"] is None


def test_unknown_or_external_statements_do_not_trigger_semantic_proposal():
    from app.agent.semantic import classify

    assert not classify("室外的空气太憋闷了").accepted
    assert not classify("给我讲讲窗户玻璃的材料").accepted
    assert not classify("风").accepted


def test_conditional_and_fog_requests_do_not_mutate_without_confirmation(isolated_cabin):
    agent, _ = make_agent(ScriptedModel())
    _, conditional = turn(agent, "如果车速低于五十公里每小时就打开车窗")
    assert conditional.model_requests == 0 and not conditional.tool_calls
    result, mist = turn(agent, "前挡风玻璃似乎起雾了")
    assert mist.model_requests == 0 and not mist.tool_calls
    assert result["pending_action"]["action"]["name"] == "set_front_defrost"
    assert isolated_cabin.get_state()["front_defrost"] is False
    _, confirm = turn(agent, "可以")
    assert confirm.model_requests == 0 and isolated_cabin.get_state()["front_defrost"] is True


def test_terminal_service_failure_is_rendered_without_model_retry(monkeypatch):
    from app.tools import services

    def provider(name, args):
        return {"kind": name, "status": "unavailable", "success": False, "message": "天气暂不可用，上游超时。",
                "data": {}, "source": {"name": "test weather"}}

    monkeypatch.setattr(services, "execute_service", provider)
    model = ScriptedModel(AIMessage(content="", tool_calls=[
        {"name": "get_weather", "args": {"location": "南京"}, "id": "weather"},
    ]))
    agent, _ = make_agent(model, enable_services=True)
    _, trace = turn(agent, "能不能帮我看看南京那边的天气呀？")
    assert trace.model_requests == 1 and trace.local_terminal_reply
    assert len(trace.tool_calls) == 1 and "超时" in trace.final_response


def test_decision_decision_contract_rejects_actions_in_abstention():
    from pydantic import ValidationError
    from app.agent.decision import IntentCandidate

    with pytest.raises(ValidationError):
        IntentCandidate(layer="rule", status="abstain", abstain_reason="conflict",
                        actions=[{"name": "set_windows", "args": {"is_open": True}}])
    with pytest.raises(ValidationError):
        IntentCandidate(layer="context", status="candidate", intent="cooler", score=0.8)
    with pytest.raises(ValidationError):
        IntentCandidate(layer="context", status="candidate", intent="cooler", requires_confirmation=False)
    with pytest.raises(ValidationError):
        IntentCandidate(layer="context", status="clarify", intent="ambiguous",
                        actions=[{"name": "set_windows", "args": {"is_open": True}}])


def test_decision_rule_uses_common_candidate_and_policy(isolated_cabin):
    agent, _ = make_agent(ScriptedModel())
    result, trace = turn(agent, "把空调调到24度")
    assert trace.intent_candidate["status"] == "candidate"
    assert trace.intent_candidate["intent"] == "set_climate"
    assert trace.intent_candidate["explicitness"] == "explicit"
    assert trace.intent_candidate["slots"] == {"temperature_c": 24.0}
    assert trace.intent_candidate["score"] is None
    assert trace.policy_decision["disposition"] == "guarded_tools"
    assert trace.route_attempts[-1] == {"stage": "rule", "status": "candidate", "reason": "unique_full_match"}
    assert result["device_focus"]["source"] == "verified_tool_result"
    assert isolated_cabin.get_state()["climate_temperature_c"] == 24


def test_decision_implicit_semantics_does_not_provide_authorized_actions(isolated_cabin):
    agent, _ = make_agent(ScriptedModel())
    result, trace = turn(agent, "风扇的风吹得太猛了")
    candidate = trace.intent_candidate
    assert candidate["intent"] == "comfort.less_fan" and candidate["explicitness"] == "implicit"
    assert candidate["actions"] == [] and candidate["score_kind"] == "similarity"
    assert trace.policy_decision["disposition"] == "request_confirmation"
    assert result["pending_action"] and result["device_focus"] is None
    before = isolated_cabin.get_state()
    assert not trace.tool_calls
    _, confirm = turn(agent, "可以，不过温度不要变")
    assert confirm.policy_decision["disposition"] == "guarded_tools"
    assert confirm.intent_candidate["constraints"] == [
        {"kind": "preserve", "field": "climate_temperature_c", "source": "user_text"}
    ]
    assert isolated_cabin.get_state()["climate_temperature_c"] == before["climate_temperature_c"]
    assert isolated_cabin.get_state()["fan_speed"] == before["fan_speed"] - 1


def test_decision_explicit_abstentions_and_model_records():
    model = ScriptedModel(AIMessage(content="这是关于空气循环的知识问答。"))
    agent, _ = make_agent(model)
    _, trace = turn(agent, "内循环和外循环有什么区别？")
    stages = {item["stage"]: item["status"] for item in trace.route_attempts}
    assert stages == {"session": "abstain", "rule": "abstain", "context": "abstain", "model": "candidate"}
    assert trace.intent_candidate["intent"] == "conversation.reply"
    assert trace.policy_decision["disposition"] == "reply"
    assert trace.model_decisions[0]["phase"] == "interpretation"


def test_decision_unverified_previous_mention_does_not_authorize_relative_action(isolated_cabin):
    # A model reply alone cannot establish a device focus.
    agent, _ = make_agent(ScriptedModel(
        AIMessage(content="请说明你想如何调整空调。"),
        AIMessage(content="", tool_calls=[
            {"name": "set_climate", "args": {"temperature_c": 28}, "id": "unverified-relative"},
        ]),
    ))
    result, _ = turn(agent, "有关空调，我想了解更多")
    assert result["device_focus"] is None
    result, trace = turn(agent, "再高两度")
    assert result["dialogue_snapshot"]["device_focus"] is None
    assert trace.route_attempts[-1]["reason"] == "missing_verified_device"
    assert not trace.tool_calls and trace.model_requests == 0
    assert result["device_focus"] is None
    assert isolated_cabin.get_state()["climate_temperature_c"] == 26


def test_decision_reset_and_cross_user_snapshot_clear_proposals():
    agent, _ = make_agent(ScriptedModel())
    turn(agent, "车里好闷", user="first")
    result, trace = turn(agent, "可以", user="second")
    assert not result["dialogue_snapshot"]["valid"]
    assert result["dialogue_snapshot"]["pending_action"] is None
    assert result["pending_action"] is None and not trace.tool_calls
    turn(agent, "车里好闷", user="second")
    result, trace = turn(agent, "/reset", user="second")
    assert result["dialogue_snapshot"]["pending_action"] is None
    assert result["dialogue_snapshot"]["device_focus"] is None
    assert result["dialogue_snapshot"]["valid"] is False
    assert result["task_state"]["status"] == "reset"


def test_decision_policy_never_directly_dispatches_implicit_candidate():
    from app.agent.decision import IntentCandidate
    from app.agent.policy import policy_for

    candidate = IntentCandidate(layer="context", status="candidate", intent="set_windows",
                                explicitness="implicit",
                                actions=[{"name": "set_windows", "args": {"is_open": True}}])
    policy = policy_for(candidate, {"decision": "actuate"}, {})
    assert policy.disposition == "clarify" and not policy.actions


def test_decision_snapshot_reader_cannot_mutate_authoritative_values():
    from app.agent.dialogue import begin_dialogue, DIALOGUE_SCHEMA_VERSION

    state = {"messages": [HumanMessage(content="再高两度")], "turn_owner": "owner",
             "followup_deadline": 100.0, "dialogue_version": DIALOGUE_SCHEMA_VERSION,
             "device_focus": {"tool": "set_climate", "user_id": "owner", "source": "verified_tool_result"}}
    reference = {"climate_temperature_c": 24}
    turn_context = begin_dialogue(state, user="owner", now=50, timeout=10,
                                  reference=reference, preferences={"temperature_c": 24})
    assert turn_context.fresh and turn_context.focus["tool"] == "set_climate"
    turn_context.reference["climate_temperature_c"] = 32
    turn_context.focus["tool"] = "set_windows"
    turn_context.messages[-1].content = "打开车窗"
    assert turn_context.reference == reference
    assert turn_context.focus["tool"] == "set_climate"
    assert turn_context.text == "再高两度"
    old = begin_dialogue({**state, "dialogue_version": 0}, user="owner", now=50, timeout=10,
                          reference=reference, preferences={})
    assert not old.fresh and old.focus is None


def test_decision_llm_fallback_can_read_verified_focus(isolated_cabin):
    agent, _ = make_agent(ScriptedModel(
        AIMessage(content="", tool_calls=[
            {"name": "set_climate", "args": {"temperature_c": 22}, "id": "first-setting"}]),
        AIMessage(content="已经调整到22度。"),
        AIMessage(content="", tool_calls=[
            {"name": "set_climate", "args": {"temperature_c": 24}, "id": "relative-setting"}]),
        AIMessage(content="已经调整到24度。"),
    ), intent_mode="baseline")
    first, _ = turn(agent, "把空调调到22度")
    assert first["device_focus"]["tool"] == "set_climate"
    _, trace = turn(agent, "再高两度")
    assert trace.intent_layer == "model" and trace.intent_candidate["intent"] == "set_climate"
    assert trace.policy_decision["disposition"] == "guarded_tools"
    assert len(trace.model_decisions) == 2
    assert trace.tool_results[0].data["success"]
    assert isolated_cabin.get_state()["climate_temperature_c"] == 24
