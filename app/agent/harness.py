"""Bound the current turn's tool loop before it can execute another batch."""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, MessagesState
from langgraph.runtime import Runtime

DEFAULT_MAX_TOOL_ROUNDS = 4
DEFAULT_MAX_TOOL_CALLS = 12


def _fingerprint(message: AIMessage) -> tuple[tuple[str, str], ...]:
    # Model-generated call IDs change on retries. Use the ordered calls and args.
    return tuple(
        (call["name"], json.dumps(call["args"], sort_keys=True, ensure_ascii=False))
        for call in message.tool_calls
    )


def build_bounded_tool_node(
    delegate: Callable[..., dict],
    *,
    max_tool_rounds: int,
    max_tool_calls: int,
):
    """Allow an entire batch or end the turn with an error result for each call."""
    if type(max_tool_rounds) is not int or max_tool_rounds < 1:
        raise ValueError("max_tool_rounds must be a positive integer")
    if type(max_tool_calls) is not int or max_tool_calls < 1:
        raise ValueError("max_tool_calls must be a positive integer")

    def bounded_tools(state: MessagesState, runtime: Runtime[Any]) -> dict:
        batches: list[AIMessage] = []
        for message in reversed(state["messages"]):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, AIMessage) and message.tool_calls:
                batches.append(message)

        if not batches:
            return delegate(state, runtime)

        current = batches[0]
        if len(batches) > 1 and _fingerprint(current) == _fingerprint(batches[1]):
            reason = "REPEATED_TOOL_BATCH"
            detail = "模型连续提出了相同的工具调用。"
        elif len(batches) > max_tool_rounds:
            reason = "TOOL_ROUND_LIMIT"
            detail = f"本轮请求超过 {max_tool_rounds} 轮工具调用。"
        elif sum(len(batch.tool_calls) for batch in batches) > max_tool_calls:
            reason = "TOOL_CALL_LIMIT"
            detail = f"本轮请求超过 {max_tool_calls} 次工具调用。"
        else:
            return delegate(state, runtime)

        result = json.dumps({
            "success": False,
            "error_code": reason,
            "message": detail,
            "stage": "harness",
        }, ensure_ascii=False)
        rejections = [
            ToolMessage(
                content=result,
                name=call["name"],
                tool_call_id=call.get("id") or "",
                status="error",
            )
            for call in current.tool_calls
        ]
        reply = AIMessage(
            content=f"{detail}本批操作已停止，请以当前座舱状态和已返回的结果为准。",
            response_metadata={"harness_stop_reason": reason},
        )
        return {"messages": [*rejections, reply]}

    return bounded_tools


def route_after_tools(state: MessagesState) -> str:
    return END if isinstance(state["messages"][-1], AIMessage) else "agent"
