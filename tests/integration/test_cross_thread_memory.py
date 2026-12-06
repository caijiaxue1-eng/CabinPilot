"""End-to-end test for automatic memory extraction and cross-thread retrieval.

Run explicitly with CABINPILOT_RUN_INTEGRATION=1 after configuring the LLM
endpoint and the selected LangGraph Store backend.
"""

import os
from uuid import uuid4

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("CABINPILOT_RUN_INTEGRATION") != "1",
        reason="Set CABINPILOT_RUN_INTEGRATION=1 to call the configured LLM.",
    ),
]


def _run_new_thread(agent, user_id: str, message: str):
    """Run one turn in a fresh thread while retaining the same user identity."""
    from langchain_core.messages import HumanMessage

    return agent.invoke(
        {"messages": [HumanMessage(content=message)]},
        config={"configurable": {"thread_id": f"memory-it-{uuid4().hex}"}},
        context={"user_id": user_id},
    )


def _requested_tool_names(result) -> list[str]:
    from langchain_core.messages import AIMessage

    return [
        call["name"]
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in (message.tool_calls or [])
    ]


def test_memory_is_saved_reused_and_overridden_across_threads() -> None:
    """A saved preference is reused, while an explicit new instruction wins."""
    from app.agent.graph import build_agent
    from app.memory.service import get_climate_preference
    from app.memory.store import get_memory_store
    from app.simulator.vehicle_simulator import vehicle_simulator
    from app.tools.vehicle import get_vehicle_state

    user_id = f"memory-integration-{uuid4().hex}"
    agent = build_agent()
    store = get_memory_store()
    vehicle_simulator.reset()

    # Thread 1: the user explicitly asks CabinPilot to remember 24 °C.
    _run_new_thread(
        agent,
        user_id,
        "请记住：我习惯把空调设置为24度。",
    )
    preference = get_climate_preference(store, user_id)
    assert preference is not None
    assert preference.temperature_c == 24

    # Thread 2: no temperature is given, so the saved preference should be used.
    result = _run_new_thread(agent, user_id, "帮我把空调调整一下。")
    assert "set_climate" in _requested_tool_names(result)
    assert float(get_vehicle_state.invoke({})["climate_temperature_c"]) == 24.0

    # Thread 3: the explicit instruction in the current turn overrides memory.
    result = _run_new_thread(agent, user_id, "请把空调调整到26度。")
    assert "set_climate" in _requested_tool_names(result)
    assert float(get_vehicle_state.invoke({})["climate_temperature_c"]) == 26.0
