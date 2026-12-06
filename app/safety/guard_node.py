"""Enforce dispatch approvals at the tool execution boundary."""
from __future__ import annotations

import json
import time
from threading import Lock
from typing import Any

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from app.evaluation.trace import decode_tool_content
from app.safety.authorization import ACTUATORS
from app.safety.dispatch_policy import (
    DispatchApproval, DispatchClarification, DispatchRefusal, call_fingerprint, review_dispatch, scope_for, tool_batch,
)
from app.services.contracts import SERVICE_INPUTS
from app.simulator.cabin import cabin_simulator

_receipt_lock = Lock()
_receipts: dict[tuple, float] = {}


def _claim(approval: DispatchApproval, now: float) -> bool:
    scope = approval.scope
    key = (("proposal", scope.user_id, scope.thread_id, approval.proposal_id) if approval.proposal_id
           else ("call", scope, approval.fingerprint))
    with _receipt_lock:
        for expired in [key for key, deadline in _receipts.items() if deadline <= now]:
            del _receipts[expired]
        if key in _receipts:
            return False
        _receipts[key] = approval.expires_at
        return True


def _rejected(call: dict, refusal: DispatchRefusal, *, stage: str, evidence: str | None = None) -> ToolMessage:
    metadata = {"dispatch_policy": {"status": "denied", "reason": refusal.reason}}
    clarification = isinstance(refusal, DispatchClarification)
    if clarification:
        metadata = {"dispatch_policy": {"status": "clarify", "reason": refusal.reason,
                                        "pending_kind": refusal.pending_kind}}
    if stage == "execution_guard":
        metadata = {"dispatch_policy": {"status": "approved", "evidence": evidence},
                    "execution_guard": {"status": "blocked", "reason": refusal.reason}}
    data = {"success": False, "error_code": refusal.code, "reason": refusal.reason,
            "message": refusal.message, "stage": stage}
    if clarification:
        data["status"] = "clarify"
    return ToolMessage(
        content=json.dumps(data, ensure_ascii=False), name=str(call.get("name") or ""),
        tool_call_id=str(call.get("id") or ""), status="success" if clarification else "error",
        response_metadata=metadata,
    )


def _guard_refusal(call: dict, permit, reason: str, message: str = "操作已失效，请重新说明要执行的动作。"):
    code = "SERVICE_REQUEST_DENIED" if call.get("name") in SERVICE_INPUTS else "UNAUTHORIZED_ACTUATION"
    return _rejected(call, DispatchRefusal(code, reason, message), stage="execution_guard",
                     evidence=getattr(permit, "evidence", None))


def _execute(call: dict, permit, scope, registered, *, now: float) -> ToolMessage:
    if isinstance(permit, DispatchRefusal):
        return _rejected(call, permit, stage="dispatch_policy")
    if not isinstance(permit, DispatchApproval):
        return _rejected(call, DispatchRefusal("DISPATCH_APPROVAL_MISSING", "NO_APPROVAL", "该操作尚未获准。"),
                         stage="dispatch_policy")
    try:
        fingerprint = call_fingerprint(call)
    except (KeyError, TypeError, ValueError):
        fingerprint = None
    if permit.scope != scope or permit.fingerprint != fingerprint or call.get("name") not in registered:
        return _guard_refusal(call, permit, "DISPATCH_APPROVAL_MISMATCH")
    if now >= permit.expires_at:
        return _guard_refusal(call, permit, "DISPATCH_APPROVAL_EXPIRED")
    if permit.relative_reference:
        field, expected = permit.relative_reference
        if cabin_simulator.get_state().get(field) != expected:
            return _guard_refusal(call, permit, "STALE_RELATIVE_REFERENCE", "设备设置已变化，请重新说明目标值。")
    if call["name"] in ACTUATORS and not _claim(permit, now):
        return _guard_refusal(call, permit, "DISPATCH_APPROVAL_REPLAYED")

    try:
        if permit.selected_place_json is not None:
            from app.tools.services import invoke_selected_route

            result = invoke_selected_route(call, json.loads(permit.selected_place_json))
        else:
            result = registered[call["name"]].invoke({**call, "type": "tool_call"})
    except ValidationError:
        return _guard_refusal(call, permit, "INVALID_TOOL_ARGUMENTS", "工具参数无效，请重新说明。")
    if not isinstance(result, ToolMessage):
        raise RuntimeError("Tool did not return a ToolMessage")
    # Simulator checks live motion constraints in the same lock as the write.
    artifact = result.artifact if isinstance(result.artifact, dict) else decode_tool_content(result.content)
    artifact = artifact if isinstance(artifact, dict) else {}
    if artifact.get("policy_allowed") is False:
        execution = {"status": "safety_blocked", "reason": artifact.get("policy_rule")}
    elif result.status == "error" or artifact.get("success") is False:
        execution = {"status": "tool_failed", "reason": artifact.get("error_code")}
    else:
        execution = {"status": "invoked"}
    return result.model_copy(update={"response_metadata": {
        **result.response_metadata, "dispatch_policy": {"status": "approved", "evidence": permit.evidence},
        "execution_guard": execution,
    }})


def execute_dispatch(state: dict, runtime: Any, registered: dict, reviewed: list,
                     *, clock=None) -> dict:
    clock = clock or time.time
    messages, calls = tool_batch(state)
    scope = scope_for(messages, runtime)
    if len(reviewed) != len(calls):
        reviewed = [None] * len(calls)
    results = []
    for call, permit in zip(calls, reviewed, strict=True):
        if call.get("name") in ACTUATORS:
            with cabin_simulator.lock:
                results.append(_execute(call, permit, scope, registered, now=clock()))
        else:
            results.append(_execute(call, permit, scope, registered, now=clock()))
    return {"messages": results}


def build_guarded_tool_node(tools: list[Any]):
    """Compose both stages inside the existing Harness tool budget."""
    registered = {tool.name: tool for tool in tools}

    def guarded_tools(state: dict[str, Any], runtime: Any) -> dict[str, Any]:
        reviewed = review_dispatch(state, runtime, registered, now=time.time())
        return execute_dispatch(state, runtime, registered, reviewed)

    return guarded_tools
