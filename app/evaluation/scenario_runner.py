"""Evaluate the current agent with fresh in-memory persistence for each scenario."""
from __future__ import annotations

import inspect
import time
from typing import Any
from uuid import uuid4

from app.evaluation.scenario_schema import BASE_STATE, VehicleScenario


def _set_scenario_state(initial: dict[str, Any]) -> None:
    from app.simulator.cabin import cabin_simulator
    from app.simulator.vehicle_simulator import vehicle_simulator
    from app.simulator.vehicle_state import VehicleState

    with cabin_simulator.lock:
        base = {key: value for key, value in initial.items() if key in BASE_STATE}
        vehicle_simulator.reset(VehicleState.model_validate(base))
        cabin_simulator.reset_hvac()
        if "fan_speed" in initial:
            cabin_simulator.set_fan_speed(initial["fan_speed"])
        if "circulation_mode" in initial:
            cabin_simulator.set_air_circulation(initial["circulation_mode"])
        if "front_defrost" in initial:
            cabin_simulator.set_front_defrost(initial["front_defrost"])


def check_runtime_compatibility() -> dict[str, str]:
    """Confirm that the agent supports dependency injection without calling a model."""
    from app.agent.graph import build_agent
    from app.simulator.cabin import cabin_simulator

    params = inspect.signature(build_agent).parameters
    if not {"memory_store", "checkpointer"}.issubset(params):
        raise RuntimeError("build_agent must accept an injected Store and checkpointer")
    for name in ("reset_hvac", "get_state", "inject_speed_for_test"):
        if not callable(getattr(cabin_simulator, name, None)):
            raise RuntimeError(f"Missing simulator method: {name}")
    return {"graph_isolation": "injected", "simulator": "vehicle"}


def run_vehicle_scenario(case: VehicleScenario) -> dict[str, Any]:
    from app.agent.graph import build_agent

    return run_scenario(case, build=build_agent)


def run_scenario(case: VehicleScenario, *, build) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    from app.evaluation.trace import make_turn_trace
    from app.llm.telemetry import capture_model_calls
    from app.memory.service import get_climate_preference
    from app.simulator.cabin import cabin_simulator as cabin

    original = cabin.get_state()
    traces: list[dict[str, Any]] = []
    thread_map: dict[str, str] = {}
    user_id = f"eval-vehicle-{case.id}-{uuid4().hex[:10]}"
    interrupted = False
    try:
        _set_scenario_state(case.initial_state)
        initial = cabin.get_state()
        store = InMemoryStore()
        agent = build(memory_store=store, checkpointer=InMemorySaver())

        for ix, step in enumerate(case.steps, 1):
            if step.speed_before_kmh is not None:
                cabin.inject_speed_for_test(step.speed_before_kmh)
            before_turn = cabin.get_state()
            if step.thread_key is None:
                thread_id = f"{case.id}-step-{ix}-{uuid4().hex[:8]}"
            else:
                key = step.thread_key
                if key not in thread_map:
                    thread_map[key] = f"{case.id}-{key}-{uuid4().hex[:8]}"
                thread_id = thread_map[key]
            config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
            message = HumanMessage(content=step.user, id=uuid4().hex)
            error = None
            start = time.monotonic()
            with capture_model_calls() as calls:
                try:
                    output = agent.invoke({"messages": [message]}, config=config, context={"user_id": user_id})
                except (Exception, KeyboardInterrupt) as exc:
                    error = type(exc).__name__
                    interrupted = isinstance(exc, KeyboardInterrupt)
                    output = {}
            elapsed = time.monotonic() - start
            if error:
                get_state = getattr(agent, "get_state", None)
                if callable(get_state):
                    try:
                        output = get_state(config).values
                    except Exception:
                        # Checkpoint recovery is supplemental to the original failure and recorded costs.
                        pass
            messages = output.get("messages", [])
            current = next((i for i, item in enumerate(messages) if item.id == message.id), None)
            trace = make_turn_trace(
                messages[current:] if current is not None else [],
                step.user, thread_id, elapsed, model_calls=calls,
                route=output.get("intent") if current is not None else None, error=error,
            )
            pending = output.get("pending_action") if current is not None else None
            if pending:
                trace.pending_action = {"kind": pending["kind"], "action": pending["action"]}
            if current is not None and error is None:
                trace.task_state = output.get("task_state")
                trace.device_focus_after = output.get("device_focus")
            trace.vehicle_state_after = cabin.get_state()
            traces.append({**trace.as_json(), "state_before": before_turn})
            if trace.error:
                break

        final = cabin.get_state()
        memory = get_climate_preference(store, user_id)
    finally:
        _set_scenario_state(original)

    return {
        "scenario_id": case.id,
        "initial_state": initial,
        "final_state": final,
        "turns": traces,
        "memory_temperature_c": memory.temperature_c if memory else None,
        "interrupted": interrupted,
    }
