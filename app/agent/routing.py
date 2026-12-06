"""High-precision local intents, shared route metadata, and bounded model context."""
from __future__ import annotations

import re
import unicodedata
from typing import Literal, NotRequired, TypedDict

from langchain_core.messages import HumanMessage, ToolMessage

from app.evaluation.trace import decode_tool_content
from app.safety.authorization import (
    ACTUATORS, current_and_default_temperature, standalone_actions, window_command_after_state_comment,
)
from app.safety.confirmation import CabinAction
from app.services.intent import service_candidates
from app.services.contracts import SERVICE_INPUTS
from app.services.reply import service_reply
from app.services.route_choice import parse_search_route
from app.simulator.safety_policy import evaluate_window_change
from app.simulator.vehicle_state import VehicleState

IntentLayer = Literal["rule", "context", "model"]
IntentMode = Literal["baseline", "shadow", "active"]


class IntentDecision(TypedDict):
    layer: IntentLayer
    decision: str
    action: NotRequired[CabinAction]
    actions: NotRequired[list[CabinAction]]
    reply: NotRequired[str]
    evidence: NotRequired[str]
    rule_id: NotRequired[str]
    change_fields: NotRequired[list[str]]
    shadow: NotRequired[dict]
    save_changes: NotRequired[dict]
    route_origin: NotRequired[str]
    task_dag: NotRequired[list[dict]]
    selected_destination: NotRequired[dict]
    focus_tool: NotRequired[str]
    slot_sources: NotRequired[dict]
    semantic: NotRequired[dict]
    candidate: NotRequired[dict]
    attempts: NotRequired[list[dict]]
    policy: NotRequired[dict]
    comfort_need: NotRequired[str]
    model_decisions: NotRequired[list[dict]]


_READS = {
    "vehicle": ("get_vehicle_state", r"(?:那就|那|现在|再|请|帮我)*(?:查询|查看|查一下|看一下|看下)(?:当前|现在的)?(?:车辆状态|车况)"),
    "cabin": ("get_cabin_environment", r"(?:那就|那|现在|再|请|帮我)*(?:查询|查看|查一下|看一下|看下)(?:当前|现在的)?(?:座舱状态|座舱环境)"),
    "cabin_settings": ("get_cabin_environment", r"(?:能不能|可以|请|帮我)?显示一下(?:车内|座舱)(?:目前|当前)?(?:各项|全部)?设置"),
    "cabin_read_keep": ("get_cabin_environment", r"(?:别|不要)(?:改变|修改)(?:风扇|风量)(?:当前的|当前)?设置[,;](?:给我|帮我)?读一下座舱环境(?:信息)?"),
    "cabin_detail": ("get_cabin_environment", r"(?:车内)?(?:风量|风速)(?:是)?(?:多少|几)[档挡]?(?:呢|吗)?(?:[?,，。；;](?:前挡风)?除雾(?:开了|开启了|关闭了|开没开)(?:吗|么)?)?"),
    "window_policy": ("get_vehicle_state", r"(?:现在|目前|此时)?(?:能|可以|能否|可不可以|能不能)(?:打开车窗|开车窗|开窗)(?:吗|么)?"),
}
_CANCEL = re.compile(r"(?:这次)?(?:先)?取消(?:操作|确认|这次操作)?|算了|先等等|不要了|不用了|先不(?:调|开|改|查)(?:了)?")
_RESET_INPUTS = {"/reset", "重置对话", "清空当前对话"}
_VAGUE_SELECTION = re.compile(r"(?:就|那就|我选|选)?(?:那个|那家|那一个)(?:吧)?")
_CONDITIONAL_WINDOW = re.compile(
    r"(?:如果|假如|要是|等到)[^,;?]{2,60}[,;]?(?:就|再|才)(?:帮我)?(?:打开车窗|开车窗|开窗)"
)
_UNSUPPORTED = re.compile(
    r"(?:请|帮我|给我)*(?:打开|开启|启动)(?:座椅按摩|座椅加热|天窗)|(?:请|帮我|给我)*播放音乐"
)
_SIMPLE_SEPARATOR = re.compile(r"[,，;；]+|(?:并且|同时|然后|并|再)(?=把|将|调|设|开|关|切|查|找|查询)")
_KEEP_OTHERS = re.compile(r"(?:别动|不要动|别改|不要改变)(?:其他|其它)(?:设备|设施|功能|设置)")


def reset_requested(text: str) -> bool:
    return _normalized(text) in _RESET_INPUTS


def cancellation_requested(text: str) -> bool:
    return _CANCEL.fullmatch(_normalized(text)) is not None


def vague_selection(text: str) -> bool:
    return _VAGUE_SELECTION.fullmatch(_normalized(text)) is not None


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().rstrip("。!?")


def _control(field: str, value, layer: IntentLayer) -> IntentDecision:
    name, arg = next((name, arg) for name, (arg, target) in ACTUATORS.items() if target == field)
    return {"layer": layer, "decision": "actuate", "action": {"name": name, "args": {arg: value}},
            "change_fields": [field]}


def _simple_batch(text: str, enable_services: bool) -> list[CabinAction]:
    """Every clause must describe a complete independent action."""
    clauses = [part.strip() for part in _SIMPLE_SEPARATOR.split(text) if part.strip()]
    if clauses and _KEEP_OTHERS.fullmatch(clauses[-1]):
        clauses.pop()
    if not 2 <= len(clauses) <= 5:
        return []
    actions = []
    for clause in clauses:
        controls = [_control(field, value, "rule")["action"]
                    for field, value in standalone_actions(clause, {}, {})]
        services = service_candidates(clause) if enable_services else []
        possibilities = [*controls, *services]
        if len(possibilities) != 1:
            return []
        actions.append(possibilities[0])
    if len({action["name"] for action in actions}) != len(actions):
        return []
    return actions


def rule_candidates(text: str, *, enable_services: bool) -> list[IntentDecision]:
    matches = []
    normalized = _normalized(text)
    for field, value in standalone_actions(text, {}, {}):
        action = _control(field, value, "rule")
        action["rule_id"] = f"actuator.{action['action']['name']}"
        matches.append(action)
    window_target = window_command_after_state_comment(text)
    if window_target is not None:
        matches.append({**_control("windows_open", window_target, "rule"), "rule_id": "actuator.set_windows"})
    for label, (name, pattern) in _READS.items():
        if re.fullmatch(pattern, normalized):
            matches.append({"layer": "rule", "decision": label, "action": {"name": name, "args": {}},
                            "rule_id": f"read.{label}"})
    combined = current_and_default_temperature(text)
    if combined is not None:
        current, preferred = combined
        matches.append({**_control("climate_temperature_c", current, "rule"),
                        "rule_id": "climate.current_and_default", "save_changes": {"temperature_c": preferred},
                        "evidence": text})
    service = parse_search_route(text) if enable_services else None
    if service is not None:
        args, origin = service
        matches.append({"layer": "rule", "decision": "search_route", "rule_id": "service.search_then_route",
                        "action": {"name": "search_places", "args": args}, "route_origin": origin})
    if enable_services:
        for action in service_candidates(text):
            matches.append({"layer": "rule", "decision": "service", "action": action,
                            "rule_id": f"service.{action['name']}",
                            "slot_sources": {key: "user_text" for key in action["args"]}})
    batch = _simple_batch(normalized, enable_services)
    if batch:
        matches.append({"layer": "rule", "decision": "batch", "actions": batch,
                        "rule_id": "actuator_or_service.independent_batch"})
    if re.fullmatch(r"你好|您好|嗨|哈喽", normalized):
        matches.append({"layer": "rule", "decision": "greeting", "rule_id": "conversation.greeting",
                        "reply": "你好，我是 CabinPilot，请问有什么需要帮忙的吗？"})
    if _UNSUPPORTED.fullmatch(normalized) or re.fullmatch(
        r"(?:请|帮我)*(?:把|将)?车速(?:调(?:整)?|设置)(?:到|成|为)?\d+(?:\.\d+)?(?:公里每小时|km/h)", normalized
    ):
        matches.append({"layer": "rule", "decision": "unsupported", "rule_id": "capability.unsupported",
                        "reply": "该功能暂未接入，当前无法控制。你可以调整空调、风量、车窗、循环和除雾。"})
    if re.fullmatch(r"(?:请)?(?:不要|别|不用)(?:打开车窗|开车窗|开窗)", normalized):
        matches.append({"layer": "rule", "decision": "keep_state", "rule_id": "authorization.keep_window",
                        "reply": "好的，车窗保持原状。"})
    if _CONDITIONAL_WINDOW.fullmatch(normalized):
        matches.append({"layer": "rule", "decision": "clarify", "rule_id": "authorization.conditional_window",
                        "reply": "条件式开窗需要明确当前操作。你希望现在查询车况还是确认开窗？"})
    return matches


def contextual_control(
    text: str, vehicle: dict, preferences: dict, *, focus: dict | None = None,
) -> IntentDecision | None:
    # Keep retired or shadowed exact rules out of this path. Only context-backed
    # relative changes and saved preference references should match here.
    if standalone_actions(text, {}, {}):
        return None
    actions = standalone_actions(text, vehicle, preferences)
    if len(actions) == 1:
        field, value = actions[0]
        decision = _control(field, value, "context")
        preference_values = standalone_actions(text, {}, preferences)
        decision["slot_sources"] = {
            "target": "long_term_preference" if (field, value) in preference_values else "user_text_and_live_state"
        }
        return decision
    if not actions and focus and focus.get("tool") in {"set_climate", "set_fan_speed"}:
        # Only a successful previous action provides a device focus.
        matches = standalone_actions(text, vehicle, preferences, focus_tool=focus["tool"])
        if len(matches) == 1:
            field, value = matches[0]
            decision = _control(field, value, "context")
            if decision["action"]["name"] == focus["tool"]:
                decision["focus_tool"] = focus["tool"]
                decision["slot_sources"] = {"device": "previous_successful_action", "target": "user_text_and_live_state"}
                return decision
    return None


def model_history(messages, start: int, user_turns: int = 6):
    """Keep complete recent turns, including the current round's tool results."""
    users = [index for index in range(start, len(messages)) if isinstance(messages[index], HumanMessage)]
    if len(users) > user_turns:
        start = users[-user_turns]
    return messages[start:]


def local_tool_reply(decision: IntentDecision, message: ToolMessage, user_text: str = "") -> str:
    data = decode_tool_content(message.content)
    if not isinstance(data, dict):
        return "本轮工具未返回可用结果。"
    action = decision["action"]
    name, args = action["name"], action["args"]
    if name in SERVICE_INPUTS:
        return service_reply(message, user_text)
    if name in ACTUATORS:
        if data.get("policy_rule") == "WINDOW_OPEN_HIGH_SPEED":
            speed = data["vehicle_state"]["speed_kmh"]
            return f"当前车速为 {speed:g} km/h，模拟器安全策略禁止开窗。"
        if data.get("success") is not True:
            if data.get("reason") == "STALE_RELATIVE_REFERENCE":
                return "座舱状态已变化，请重新发出调整指令。"
            return str(data.get("message") or "本次操作未能完成。")
        if name == "set_climate":
            return f"空调已设为 {args['temperature_c']:g}℃。"
        if name == "set_fan_speed":
            return f"风量已设为 {args['level']} 档。"
        if name == "set_windows":
            return "车窗已打开。" if args["is_open"] else "车窗已关闭。"
        if name == "set_air_circulation":
            return "已切换到内循环。" if args["mode"] == "inner" else "已切换到外循环。"
        return "前挡风除雾已开启。" if args["enabled"] else "前挡风除雾已关闭。"
    if "speed_kmh" not in data:
        return "本轮未取得有效车况。"
    speed = data["speed_kmh"]
    if decision["decision"] == "window_policy":
        state = VehicleState.model_validate(data)
        allowed = evaluate_window_change(state, True).allowed
        return f"当前车速为 {speed:g} km/h，模拟器{'允许' if allowed else '禁止'}开窗。"
    if decision["decision"] == "cabin_detail":
        reply = f"当前风量为 {data['fan_speed']} 档。"
        if "除雾" in user_text:
            reply += f"前挡风除雾已{'开启' if data['front_defrost'] else '关闭'}。"
        return reply

    window = "已打开" if data["windows_open"] else "已关闭"
    reply = (
        f"车速 {speed:g} km/h，电量 {data['battery_soc']:g}%，"
        f"空调 {data['climate_temperature_c']:g}℃，车窗{window}。"
    )
    if name == "get_cabin_environment":
        mode = "内循环" if data["circulation_mode"] == "inner" else "外循环"
        defrost = "开启" if data["front_defrost"] else "关闭"
        reply += f"风量 {data['fan_speed']} 档，{mode}，前挡风除雾{defrost}。"
    return reply


def current_results(messages) -> list[tuple[CabinAction, ToolMessage]]:
    """Associate this turn's tool results with their exact requests."""
    start = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)), 0)
    calls = {}
    results = []
    for message in messages[start + 1:]:
        if isinstance(message, ToolMessage):
            call = calls.get(message.tool_call_id)
            if call:
                results.append((call, message))
        else:
            for call in getattr(message, "tool_calls", []):
                calls[call["id"]] = {"name": call["name"], "args": call["args"]}
    return results


def batch_reply(messages, text: str) -> str:
    replies = []
    for action, message in current_results(messages):
        name = action["name"]
        if name in ACTUATORS or name in SERVICE_INPUTS or name in {"get_cabin_environment", "get_vehicle_state"}:
            replies.append(local_tool_reply({"layer": "rule", "decision": "actuate", "action": action}, message, text))
        else:
            raw = decode_tool_content(message.content)
            replies.append(str(raw.get("message") or "本次工具调用未能完成。") if isinstance(raw, dict)
                           else "本次工具调用未能完成。")
    return "\n".join(replies) or "本轮操作未取得可用结果。"


def terminal_tool_failure(messages) -> bool:
    """A definitive denial or unavailable service cannot be retried by the model."""
    for _, message in current_results(messages):
        raw = decode_tool_content(message.content)
        if isinstance(raw, dict) and (
            raw.get("status") == "unavailable"
            or raw.get("error_code") in {"UNAUTHORIZED_ACTUATION", "SERVICE_REQUEST_DENIED", "INVALID_PROPOSAL_BATCH"}
        ):
            return True
    return False
