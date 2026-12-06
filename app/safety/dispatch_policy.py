"""Review proposed tool calls against server-owned evidence before dispatch."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.config import get_config
from pydantic import ValidationError

from app.agent.task_dag import progress as dag_progress
from app.memory.service import get_climate_preference, get_hvac_preference
from app.safety.authorization import ACTUATORS, actuator_clarification, authorize_tool_call, matches_target
from app.services.authority import service_authorized
from app.services.contracts import SERVICE_INPUTS
from app.simulator.cabin import cabin_simulator

APPROVAL_TTL = 60.0
PROPOSAL_TOOLS = {"suggest_comfort_adjustment", "suggest_cabin_preference"}
ACTUATION_MESSAGE = "请明确说明这次要调整的设备和目标值。"


@dataclass(frozen=True)
class DispatchScope:
    user_id: str
    thread_id: str
    turn_id: str
    batch_id: str


@dataclass(frozen=True)
class DispatchApproval:
    scope: DispatchScope
    fingerprint: str
    expires_at: float
    evidence: str
    relative_reference: tuple[str, float] | None = None
    selected_place_json: str | None = None
    proposal_id: str | None = None


@dataclass(frozen=True)
class DispatchRefusal:
    code: str
    reason: str
    message: str


@dataclass(frozen=True)
class DispatchClarification(DispatchRefusal):
    pending_kind: Literal["temperature_target", "confirm_action"] | None = None


def tool_batch(state: dict) -> tuple[list, list[dict]]:
    messages = (state.get("messages") or [])[state.get("history_start", 0):]
    if not messages or not isinstance(messages[-1], AIMessage):
        raise ValueError("Dispatch requires a tool-proposing AIMessage")
    return messages, list(messages[-1].tool_calls)


def scope_for(messages: list, runtime: Any) -> DispatchScope:
    user = next((msg for msg in reversed(messages) if isinstance(msg, HumanMessage)), None)
    try:
        config = get_config()
    except RuntimeError:
        config = {}
    thread = (config.get("configurable") or {}).get("thread_id", "")
    batch = messages[-1]
    return DispatchScope(
        str((runtime.context or {}).get("user_id", "")).strip(),
        str(thread), str(user.id or id(user)) if user else "",
        str(batch.id or id(batch)),
    )


def call_fingerprint(call: dict) -> str:
    serialized = json.dumps(
        [call["id"], call["name"], call["args"]], ensure_ascii=False,
        sort_keys=True, allow_nan=False, separators=(",", ":"),
    )
    return sha256(serialized.encode("utf-8")).hexdigest()


def _no_actuation(reason: str) -> DispatchRefusal:
    return DispatchRefusal("UNAUTHORIZED_ACTUATION", reason, ACTUATION_MESSAGE)


def _service_evidence(call: dict, messages: list, state: dict) -> tuple[str, str | None] | DispatchRefusal:
    name, args = call["name"], call["args"]
    try:
        SERVICE_INPUTS[name].model_validate(args)
    except ValidationError:
        return DispatchRefusal("SERVICE_REQUEST_DENIED", "INVALID_TOOL_ARGUMENTS", "请补全查询所需的信息。")
    intent = state.get("intent") or {}
    route = (state.get("dialogue_snapshot") or {}).get("pending_route") or {}
    selected = intent.get("selected_destination")
    if (name == "plan_route" and selected and intent.get("action") == {"name": name, "args": args}
            and (selected == route.get("destination") or selected in route.get("places", []))):
        return "verified_route_choice", json.dumps(selected, ensure_ascii=False, sort_keys=True, allow_nan=False)
    is_choice = any(key.endswith("_choice") and value is not None for key, value in args.items())
    if (is_choice and not state.get("allow_service_choice")) or not service_authorized(name, args, messages):
        return DispatchRefusal("SERVICE_REQUEST_DENIED", "QUERY_NOT_REQUESTED",
                               "联网查询需要你明确指定地点或主题。")
    return ("verified_service_choice" if is_choice else "user_query"), None


def _focus_for(state: dict, scope: DispatchScope, call: dict) -> str | None:
    snapshot = state.get("dialogue_snapshot")
    if snapshot is not None:
        focus = snapshot.get("device_focus") or {}
        if (snapshot.get("valid") and focus.get("source") == "verified_tool_result"
                and focus.get("user_id") == scope.user_id):
            return focus.get("tool")
        return None
    intent = state.get("intent") or {}
    if intent.get("action") == {"name": call["name"], "args": call["args"]}:
        return intent.get("focus_tool")
    return None


def _confirmation(state: dict, messages: list, call: dict, now: float):
    confirmed = state["confirmed_action"]
    origin = state.get("confirmation_origin") or {}
    name, args = call["name"], call["args"]
    if not (len(messages) >= 2 and isinstance(messages[-2], HumanMessage)
            and name == confirmed["name"]
            and matches_target(name, args, confirmed["args"].get(ACTUATORS[name][0]))):
        return _no_actuation("CONFIRMED_ACTION_ONLY")
    if not origin.get("proposal_id") or now >= origin.get("expires_at", 0):
        return _no_actuation("CONFIRMATION_EXPIRED")
    return origin


def review_dispatch(state: dict, runtime: Any, registered: dict, *, now: float
                    ) -> list[DispatchApproval | DispatchRefusal]:
    messages, calls = tool_batch(state)
    scope = scope_for(messages, runtime)
    if any(call.get("name") in PROPOSAL_TOOLS for call in calls):
        return [DispatchRefusal("INVALID_PROPOSAL_BATCH", "PROPOSAL_ONLY",
                                "建议需要单独提出并确认。")] * len(calls)
    if state.get("turn_owner", scope.user_id) != scope.user_id or not scope.turn_id:
        return [_no_actuation("INVALID_DISPATCH_SCOPE")] * len(calls)

    ids = Counter(call.get("id") for call in calls)
    names = {call.get("name") for call in calls}
    user_texts = [msg.content for msg in messages if isinstance(msg, HumanMessage) and isinstance(msg.content, str)]
    dag = (state.get("intent") or {}).get("task_dag")
    ready = {node["action"]["name"]: node for node in dag_progress(dag, messages).ready} if dag else {}
    counts_by_name = Counter(call.get("name") for call in calls)
    vehicle_state = cabin_simulator.get_state()
    reference = state.get("reference_state") or vehicle_state
    temperature, hvac = None, None
    if runtime.store is not None and scope.user_id:
        if "set_climate" in names:
            pref = get_climate_preference(runtime.store, scope.user_id)
            temperature = pref.temperature_c if pref else None
        if names & {"set_fan_speed", "set_air_circulation"}:
            pref = get_hvac_preference(runtime.store, scope.user_id)
            hvac = pref.model_dump() if pref else None

    reviewed = []
    confirmed_used = False
    for call in calls:
        name, call_id = call.get("name"), call.get("id")
        if not call_id or ids[call_id] != 1 or not isinstance(call.get("args"), dict):
            reviewed.append(_no_actuation("MALFORMED_OR_DUPLICATE_CALL"))
            continue
        if name not in registered:
            reviewed.append(_no_actuation("UNREGISTERED_TOOL_DENIED"))
            continue
        try:
            fingerprint = call_fingerprint(call)
        except (TypeError, ValueError):
            reviewed.append(_no_actuation("INVALID_TOOL_ARGUMENTS"))
            continue
        expires = now + APPROVAL_TTL
        scoped_texts, scoped_messages = user_texts, messages
        if dag:
            node = ready.get(name)
            if node is None or node["action"]["args"] != call["args"] or counts_by_name[name] != 1:
                reviewed.append(DispatchRefusal("DAG_STEP_NOT_READY", "UNPLANNED_OR_BLOCKED_STEP",
                                                "该步骤尚未满足依赖，或不在本次明确请求内。"))
                continue
            # Use the exact parsed clause for semantic authorization. The permit
            # remains scoped to the original user, turn, batch, and call.
            scoped_texts = [node["clause"]]
            scoped_messages = [HumanMessage(content=node["clause"])]
        if name in SERVICE_INPUTS:
            result = _service_evidence(call, scoped_messages, state)
            if isinstance(result, DispatchRefusal):
                reviewed.append(result)
            else:
                evidence, selected_json = result
                reviewed.append(DispatchApproval(scope, fingerprint, expires, evidence,
                                                 selected_place_json=selected_json))
            continue
        if state.get("confirmed_action") and name in ACTUATORS:
            origin = _no_actuation("CONFIRMED_ACTION_ONLY") if confirmed_used else _confirmation(
                state, messages, call, now,
            )
            if isinstance(origin, DispatchRefusal):
                reviewed.append(origin)
            else:
                confirmed_used = True
                reviewed.append(DispatchApproval(scope, fingerprint, min(expires, origin["expires_at"]),
                                                 "confirmed_proposal", proposal_id=origin["proposal_id"]))
            continue
        auth = authorize_tool_call(
            call, scoped_texts, vehicle_state=vehicle_state, reference_state=reference,
            temperature_preference=temperature, hvac_preferences=hvac,
            focus_tool=_focus_for(state, scope, call), allow_history_inference="dialogue_snapshot" not in state,
        )
        if auth.allowed:
            reviewed.append(DispatchApproval(scope, fingerprint, expires, auth.reason.lower(), auth.relative_reference))
            continue
        if not dag and auth.reason == "NO_EXPLICIT_TARGET" and name in ACTUATORS and len(calls) == 1 and user_texts:
            clarification = actuator_clarification(name, call["args"], user_texts[-1])
            if clarification is not None:
                kind, question = clarification
                reviewed.append(DispatchClarification("ACTUATION_CLARIFICATION_REQUIRED", auth.reason, question, kind))
                continue
        reviewed.append(_no_actuation(auth.reason))
    return reviewed
