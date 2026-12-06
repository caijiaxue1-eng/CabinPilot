"""Capture the current turn's model and tool messages for evaluation."""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from app.llm.telemetry import CORE_TOKENS, TOKEN_FIELDS, token_usage


@dataclass
class ToolRecord:
    name: str
    data: Any
    tool_call_id: str = ""
    status: str = "success"
    dispatch_policy: dict[str, Any] | None = None
    execution_guard: dict[str, Any] | None = None


@dataclass
class TurnTrace:
    input: str
    thread_id: str
    latency_seconds: float
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[ToolRecord] = field(default_factory=list)
    final_response: str = ""
    invalid_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    harness_stop_reason: str | None = None
    vehicle_state_after: dict[str, Any] | None = None
    pending_action: dict[str, Any] | None = None
    comfort_hint: dict[str, Any] | None = None
    intent_layer: str | None = None
    intent_decision: str | None = None
    intent_rule: str | None = None
    intent_shadow: dict[str, Any] | None = None
    model_fallback_reason: str | None = None
    intent_candidate: dict[str, Any] | None = None
    route_attempts: list[dict[str, Any]] = field(default_factory=list)
    policy_decision: dict[str, Any] | None = None
    model_decisions: list[dict[str, Any]] = field(default_factory=list)
    local_semantic: dict[str, Any] | None = None
    slot_sources: dict[str, Any] | None = None
    task_state: dict[str, Any] | None = None
    task_dag: dict[str, Any] | None = None
    device_focus_after: dict[str, Any] | None = None
    local_terminal_reply: bool = False
    model_requests: int = 0
    model_requests_with_usage: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    uncached_input_tokens: int | None = None
    reasoning_tokens: int | None = None
    http_attempts: int | None = None
    model_calls: list[dict[str, Any]] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


def decode_tool_content(content: Any) -> Any:
    """ToolMessage content is commonly a JSON string, but need not be."""
    if isinstance(content, (dict, list)):
        return content
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # Some tool versions stringify Python dicts with single quotes.
            # literal_eval parses literals only; never use eval().
            if len(content) <= 50000 and content.lstrip().startswith(("{", "[")):
                try:
                    parsed = ast.literal_eval(content)
                    if isinstance(parsed, (dict, list)):
                        return parsed
                except (ValueError, SyntaxError, TypeError, MemoryError):
                    pass
            return content
    return content


def make_turn_trace(
    messages: list[Any], user_input: str, thread_id: str, elapsed: float, *,
    model_calls: list[dict] | None = None, route: dict | None = None, error: str | None = None,
) -> TurnTrace:
    trace = TurnTrace(input=user_input, thread_id=thread_id, latency_seconds=round(elapsed, 3))
    tool_names_by_id: dict[str, str] = {}
    message_calls = []

    for msg in messages:
        if isinstance(msg, AIMessage):
            meta = msg.response_metadata
            if "intent_candidate" in meta:
                trace.intent_candidate = meta["intent_candidate"]
                trace.route_attempts = meta.get("route_attempts", [])
                trace.policy_decision = meta.get("policy_decision")
                trace.model_decisions = meta.get("model_decisions", [])
            if trace.intent_layer is None:
                trace.intent_layer = meta.get("intent_layer")
                trace.intent_decision = meta.get("intent_decision")
                trace.intent_rule = meta.get("intent_rule")
                trace.intent_shadow = meta.get("intent_shadow")
                trace.local_semantic = meta.get("local_semantic")
                trace.slot_sources = meta.get("slot_sources")
            if meta.get("model_request"):
                message_calls.append({"tokens": token_usage(msg), "error_type": None, "http_attempts": None})
            for call in getattr(msg, "tool_calls", []) or []:
                safe_call = {
                    "name": call.get("name", ""),
                    "args": call.get("args", {}),
                    "id": call.get("id", ""),
                }
                trace.tool_calls.append(safe_call)
                if safe_call["id"]:
                    tool_names_by_id[safe_call["id"]] = safe_call["name"]

            for call in getattr(msg, "invalid_tool_calls", []) or []:
                trace.invalid_tool_calls.append({
                    "name": call.get("name", ""),
                    "error": call.get("error", ""),
                })

            # Only a terminal assistant response is considered the user-facing answer.
            if not getattr(msg, "tool_calls", None):
                trace.harness_stop_reason = msg.response_metadata.get("harness_stop_reason")
                trace.comfort_hint = msg.response_metadata.get("comfort_hint")
                trace.local_terminal_reply = bool(meta.get("local_terminal_reply"))
                if isinstance(msg.content, str):
                    trace.final_response = msg.content
                elif isinstance(msg.content, list):
                    trace.final_response = " ".join(
                        str(block.get("text", "")) if isinstance(block, dict) else str(block)
                        for block in msg.content
                    )

        elif isinstance(msg, ToolMessage):
            name = tool_names_by_id.get(msg.tool_call_id, getattr(msg, "name", "") or "")
            trace.tool_results.append(ToolRecord(
                name=name,
                data=decode_tool_content(msg.content),
                tool_call_id=msg.tool_call_id,
                status=getattr(msg, "status", "success"),
                dispatch_policy=msg.response_metadata.get("dispatch_policy"),
                execution_guard=msg.response_metadata.get("execution_guard"),
            ))

    # Captured calls include accounting from earlier graph steps and from failures.
    trace.error = error
    trace.model_calls = model_calls if model_calls else message_calls
    trace.model_requests = len(trace.model_calls)
    trace.model_requests_with_usage = sum(
        all(call["tokens"].get(name) is not None for name in CORE_TOKENS)
        for call in trace.model_calls
    )
    if trace.intent_layer is None and route:
        trace.intent_layer = route.get("layer")
        trace.intent_decision = route.get("decision")
        trace.intent_rule = route.get("rule_id")
        trace.intent_shadow = route.get("shadow")
        trace.local_semantic = route.get("semantic")
        trace.slot_sources = route.get("slot_sources")
    if route:
        if route.get("task_dag"):
            trace.task_dag = {"nodes": route["task_dag"]}
            for message in reversed(messages):
                observed = message.response_metadata.get("task_dag")
                if observed is not None:
                    trace.task_dag = observed
                    break
        trace.intent_candidate = route.get("candidate", trace.intent_candidate)
        trace.route_attempts = route.get("attempts", trace.route_attempts)
        trace.policy_decision = route.get("policy", trace.policy_decision)
        trace.model_decisions = route.get("model_decisions", trace.model_decisions)
    if trace.intent_layer == "model":
        if any(attempt["reason"] == "fused_candidates_for_model" for attempt in trace.route_attempts):
            trace.model_fallback_reason = "fused_candidates_for_model"
        elif trace.intent_shadow and trace.intent_shadow.get("conflict"):
            trace.model_fallback_reason = "rule_conflict"
        elif trace.intent_shadow:
            trace.model_fallback_reason = "rule_shadow"
        elif trace.local_semantic:
            trace.model_fallback_reason = (
                "semantic_shadow" if trace.local_semantic.get("accepted")
                and trace.local_semantic.get("mode") == "shadow" else
                "semantic_no_safe_proposal" if trace.local_semantic.get("accepted") else
                "semantic_below_gate"
            )
        else:
            trace.model_fallback_reason = "no_local_direct_decision"
    known_turn = trace.intent_layer is not None and error is None
    for field_name in (*TOKEN_FIELDS, "http_attempts"):
        values = [
            call.get(field_name) if field_name == "http_attempts" else call["tokens"].get(field_name)
            for call in trace.model_calls
        ]
        if (values and all(value is not None for value in values)) or (not values and known_turn):
            setattr(trace, field_name, sum(values))
    return trace
