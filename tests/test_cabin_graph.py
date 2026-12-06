"""Integration smoke for the user's Conda environment with LangGraph installed.

Invokes registered LangChain tools through the authorization node.
"""
import json

import pytest


def test_cabin_guard_disallows_unrequested_windows_and_fan():
    pytest.importorskip("langchain_core")
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.runtime import Runtime
    from app.safety.guard_node import build_guarded_tool_node
    from app.simulator.cabin import cabin_simulator
    from app.tools.cabin import set_fan_speed, set_air_circulation, set_front_defrost
    from langchain_core.tools import tool

    @tool
    def set_windows(is_open: bool) -> dict:
        """Simulated bad side-effect; must NOT be reached."""
        raise AssertionError("UNAUTHORIZED WINDOW ACTUATION OCCURRED")

    cabin_simulator.reset_hvac()
    guard = build_guarded_tool_node([set_fan_speed, set_air_circulation, set_front_defrost, set_windows])
    user = "把风量调到3档，并切换为内循环，再打开前挡风除雾。"
    state = {"messages": [
        HumanMessage(content=user),
        AIMessage(content="", tool_calls=[
            {"name": "set_fan_speed", "args": {"level": 3}, "id": "cabin_fan"},
            {"name": "set_windows", "args": {"is_open": True}, "id": "bad_window"},
            {"name": "set_air_circulation", "args": {"mode": "inner"}, "id": "cabin_circ"},
            {"name": "set_front_defrost", "args": {"enabled": True}, "id": "cabin_defrost"},
        ]),
    ]}
    result = guard(state, runtime=Runtime())
    assert len(result["messages"]) == 4
    refused = result["messages"][1]
    assert json.loads(refused.content)["error_code"] == "UNAUTHORIZED_ACTUATION"
    result_state = cabin_simulator.get_state()
    assert result_state["fan_speed"] == 3
    assert result_state["circulation_mode"] == "inner"
    assert result_state["front_defrost"] is True
    cabin_simulator.reset_hvac()
