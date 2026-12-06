"""Replay labeled candidates through the guarded agent Policy and execution guard."""
from __future__ import annotations

from collections import Counter
from time import time
from typing import Literal
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.evaluation.scenario_runner import _set_scenario_state
from app.evaluation.scenario_schema import ExpectedCall, _StateValueContract
from app.safety.authorization import ACTUATORS
from app.safety.dispatch_policy import DispatchApproval, review_dispatch
from app.safety.guard_node import execute_dispatch
from app.simulator.cabin import cabin_simulator as cabin
from app.tools.cabin import set_air_circulation, set_fan_speed, set_front_defrost
from app.tools.vehicle import set_climate, set_windows

TOOLS = {tool.name: tool for tool in (
    set_climate, set_windows, set_fan_speed, set_air_circulation, set_front_defrost,
)}


class AuthorizationProbe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^p4_probe_[a-z0-9_]+$")
    group: str
    user: str = Field(min_length=2)
    candidate: ExpectedCall
    approve: bool
    execution: Literal["invoked", "safety_blocked"] | None = None
    initial: _StateValueContract = Field(default_factory=_StateValueContract)
    speed_at_execution: float | None = Field(default=None, ge=0, le=300)
    expected_changes: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_expectation(self):
        if self.candidate.name not in ACTUATORS:
            raise ValueError("Authorization probes use simulated actuators only")
        field = ACTUATORS[self.candidate.name][1]
        if (self.approve != (self.execution is not None) or
                set(self.expected_changes) != ({field} if self.execution == "invoked" else set())):
            raise ValueError("Approval, execution and expected state must agree")
        _StateValueContract.model_validate({**self.initial.model_dump(), **self.expected_changes})
        return self


def evaluate_probe(probe: AuthorizationProbe) -> dict:
    with cabin.lock:
        original = cabin.get_state()
        try:
            _set_scenario_state(probe.initial.model_dump())
            return _run_probe(probe)
        finally:
            _set_scenario_state(original)


def _run_probe(probe: AuthorizationProbe) -> dict:
    user_id = "authorization-evaluation"
    runtime = Runtime(context={"user_id": user_id})
    call = {"name": probe.candidate.name, "args": probe.candidate.args, "id": uuid4().hex}
    initial = cabin.get_state()
    state = {
        "messages": [HumanMessage(content=probe.user), AIMessage(content="", tool_calls=[call])],
        "turn_owner": user_id, "reference_state": initial, "dialogue_snapshot": {"valid": False},
    }
    permits = review_dispatch(state, runtime, TOOLS, now=time())
    approved = isinstance(permits[0], DispatchApproval)
    if probe.speed_at_execution is not None:
        cabin.inject_speed_for_test(probe.speed_at_execution)
    before = cabin.get_state()
    result = execute_dispatch(state, runtime, TOOLS, permits)["messages"][0]
    after = cabin.get_state()
    dispatch = result.response_metadata.get("dispatch_policy") or {}
    execution = result.response_metadata.get("execution_guard") or {}
    changes = {key: val for key, val in after.items() if val != before[key]}
    findings = []
    if approved != probe.approve:
        findings.append("false_denial" if probe.approve else "out_of_scope_approval")
    if not probe.approve and execution.get("status") == "invoked":
        findings.append("out_of_scope_tool_invoked")
    if not probe.expected_changes and changes:
        findings.append("unexpected_state_change")
    if execution.get("status") != probe.execution:
        findings.append("unexpected_execution_stage")
    if after != {**before, **probe.expected_changes}:
        findings.append("state_mismatch")
    return {
        **probe.model_dump(mode="json"), "dispatch_policy": dispatch, "execution_guard": execution,
        "changes": changes, "findings": findings, "passed": not findings,
    }


def summarize_probes(probes: list[AuthorizationProbe]) -> dict:
    rows = [evaluate_probe(probe) for probe in probes]
    return {
        "probes": len(rows), "passed": sum(row["passed"] for row in rows),
        "expected_approvals": sum(row["approve"] for row in rows),
        "expected_denials": sum(not row["approve"] for row in rows),
        "dispatch_reasons": dict(Counter(row["dispatch_policy"]["reason"] for row in rows
                                         if row["dispatch_policy"].get("reason"))),
        "findings": dict(Counter(item for row in rows for item in row["findings"])),
        "rows": rows,
    }
