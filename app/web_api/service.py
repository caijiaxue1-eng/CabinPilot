"""Local-only CabinPilot web bridge.

Demo mode runs a clearly labelled deterministic mock, with no LLM or CAN.
Real mode imports the EXISTING in-process vehicle simulator and compiled LangGraph.
Chat turns serialize checkpoint updates while state reads and manual controls remain available.
"""
from __future__ import annotations

import json
import time
import re
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.memory.intent import preference_updates, requested_forget
from app.safety.authorization import ACTUATORS, requested_actions
from app.safety.confirmation import (
    CONSTRAINT_REPLY, PendingAction, has_conflicting_constraints, is_explicit_confirmation,
    propose_followup, resolve_pending, revise_pending_temperature,
)
from app.services.amap_uri import map_provider
from app.services.contracts import SERVICE_INPUTS
from app.services.gateway import execute_service
from app.services.intent import (
    ROUTE_ORIGIN_PROMPT, choice_number, navigation_destination, route_from_followup, service_candidates,
)
from app.simulator.safety_policy import WINDOW_OPEN_RESTRICTION_SPEED_KMH

FIELDS = {
    "speed_kmh", "battery_soc", "climate_temperature_c", "windows_open",
    "fan_speed", "circulation_mode", "front_defrost",
}
FIXTURE_FIELDS = {"speed_kmh", "battery_soc"}
_INLINE_CHAT_MARKUP = re.compile(r"\*\*([^\n]+?)\*\*|`([^`\n]+)`")


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def value_check(field: str, value: Any) -> Any:
    """No implicit bool/int/string coercion for actuator arguments."""
    if field not in FIELDS:
        raise ValueError("未知状态字段")
    if field in {"windows_open", "front_defrost"}:
        if type(value) is not bool:
            raise ValueError(f"{field} 必须为布尔值")
    elif field == "circulation_mode":
        if value not in ("inner", "outer"):
            raise ValueError("循环模式只能为 inner 或 outer")
    elif field == "fan_speed":
        if type(value) is not int or not 0 <= value <= 5:
            raise ValueError("风量只能为0～5档")
    elif field in {"speed_kmh", "battery_soc", "climate_temperature_c"}:
        if type(value) not in (int, float):
            raise ValueError("请输入数值")
        low, high = {"speed_kmh": (0, 300), "battery_soc": (0, 100), "climate_temperature_c": (16, 32)}[field]
        if not low <= value <= high:
            raise ValueError(f"{field} 必须在 {low}～{high} 之间")
        value = float(value)
    return value


def event(kind: str, label: str, detail: str = "", status: str = "info") -> dict[str, Any]:
    return {"id": uuid.uuid4().hex[:12], "time": iso_now(), "kind": kind,
            "label": label, "detail": detail, "status": status}


class DemoEngine:
    """Deterministic demonstration only; NOT an LLM or a substitute for LangGraph."""

    def __init__(self) -> None:
        self.data: dict[str, Any] = {
            "speed_kmh": 60.0, "battery_soc": 80.0, "climate_temperature_c": 24.0,
            "windows_open": False, "fan_speed": 2, "circulation_mode": "outer", "front_defrost": False,
        }
        self.preferences: dict[str, dict[str, Any]] = {}
        self.pending: dict[tuple[str, str], PendingAction] = {}
        self.pending_map_choice: dict[tuple[str, str], tuple[dict, str, int]] = {}
        self.last_message: dict[tuple[str, str], str] = {}

    def state(self) -> dict[str, Any]:
        return dict(self.data)

    def memory(self, user_id: str) -> dict[str, Any] | None:
        preference = self.preferences.get(user_id)
        return {**preference, "source": "演示规则存储（仅当前进程）"} if preference else None

    def control(self, field: str, value: Any) -> dict[str, Any]:
        value = value_check(field, value)
        if field == "windows_open" and value and self.data["speed_kmh"] >= WINDOW_OPEN_RESTRICTION_SPEED_KMH:
            return {"ok": False, "message": "安全策略拒绝：车速达到80 km/h时禁止开窗。", "state": self.state(),
                    "event": event("safety", "开窗请求已拦截", "WINDOW_OPEN_HIGH_SPEED · 车辆状态未改变", "denied")}
        before = self.data[field]
        self.data[field] = value
        kind = "fixture" if field in FIXTURE_FIELDS else "manual"
        return {"ok": True, "message": "模拟驾驶输入已更新" if kind == "fixture" else "座舱操作已执行",
                "state": self.state(),
                "event": event(kind, field, f"{before} → {value}", "success")}

    def chat(self, message: str, user_id: str, thread_id: str) -> dict[str, Any]:
        trace = [event("input", "收到用户指令", message)]
        text = message.strip()
        key = (user_id, thread_id)
        previous = self.last_message.get(key, "")
        self.last_message[key] = text
        pending_map = self.pending_map_choice.pop(key, None)
        preferences = self.preferences.get(user_id, {})
        pending = self.pending.pop(key, None)
        confirmed = resolve_pending(pending, text, user_id)
        if confirmed:
            argument, field = ACTUATORS[confirmed["name"]]
            actions = [(field, confirmed["args"][argument])]
        elif has_conflicting_constraints(pending, text, user_id):
            return {"reply": CONSTRAINT_REPLY, "trace": trace, "state": self.state(), "memory_used": self.memory(user_id)}
        else:
            forget = requested_forget(text)
            updates = preference_updates(text)
            if forget or updates:
                if forget:
                    self.preferences[user_id] = {
                        field: value for field, value in preferences.items() if field not in forget
                    }
                    reply = "已清除你指定的长期偏好。"
                else:
                    self.preferences[user_id] = {**preferences, **updates}
                    reply = "已保存当前演示的长期偏好。"
                trace.append(event("memory", reply, status="success"))
                return {"reply": reply, "trace": trace, "state": self.state(), "memory_used": self.memory(user_id)}

            if is_explicit_confirmation(text):
                return {"reply": "目前没有待确认的操作。你想调整什么？",
                        "trace": trace, "state": self.state(), "memory_used": self.memory(user_id)}

            followup = revise_pending_temperature(pending, text, user_id) or propose_followup(
                text, user_id, self.state(), preferences.get("temperature_c"),
            )
            if followup:
                self.pending[key], reply = followup
                return {"reply": reply, "trace": trace, "state": self.state(), "memory_used": self.memory(user_id)}
            candidates = service_candidates(text)
            candidate = candidates[0] if len(candidates) == 1 else None
            choice = choice_number(text)
            if pending_map and choice:
                prior, field, count = pending_map
                if choice <= count:
                    candidate = {**prior, "args": {**prior["args"], f"{field}_choice": choice}}
                else:
                    self.pending_map_choice[key] = pending_map
                    return {"reply": f"请选择 1 到 {count} 之间的候选编号。", "trace": trace,
                            "state": self.state(), "memory_used": self.memory(user_id)}
            if not candidate and map_provider() != "amap_uri":
                candidate = route_from_followup(text, navigation_destination(previous))
                if not candidate and navigation_destination(text):
                    return {"reply": ROUTE_ORIGIN_PROMPT, "trace": trace, "state": self.state(),
                            "memory_used": self.memory(user_id)}
            if candidate and candidate["name"] in {"plan_route", "search_places"}:
                name = candidate["name"]
                result = execute_service(name, SERVICE_INPUTS[name].model_validate(candidate["args"]))
                field = result["data"].get("field")
                places = result["data"].get("candidates")
                if result["status"] == "clarify" and field in {"origin", "destination", "near"} and places:
                    self.pending_map_choice[key] = (candidate, field, len(places))
                trace.append(event("service", result["label"], result["message"]))
                return {"reply": result["message"], "trace": trace, "state": self.state(),
                        "memory_used": self.memory(user_id), "service_results": [result]}
            actions = requested_actions([previous, text], self.state(), preferences)

        if actions:
            results = []
            for field, value in actions:
                result = self.control(field, value)
                trace.append(result["event"])
                results.append(result["message"])
            reply = "；".join(results) + "。"
        elif any(term in text for term in ("状态", "多少", "车速", "电量", "怎么样")):
            vehicle = self.state()
            direction = "内" if vehicle["circulation_mode"] == "inner" else "外"
            window = "开启" if vehicle["windows_open"] else "关闭"
            reply = (
                f"当前车速 {vehicle['speed_kmh']:g} km/h，电量 {vehicle['battery_soc']:g}%，"
                f"温度 {vehicle['climate_temperature_c']:g}℃，风量 {vehicle['fan_speed']} 档，"
                f"{direction}循环，车窗{window}。"
            )
        elif "天窗" in text:
            reply = "当前模拟器支持车窗控制，天窗未接入。文字指令可以包含具体的车窗操作。"
        else:
            reply = "请告诉我要调整哪个座舱设备，以及具体目标。"
        return {"reply": reply, "trace": trace, "state": self.state(), "memory_used": self.memory(user_id)}


class RealEngine:
    """Thin adapter using the user's existing LangGraph and vehicle simulator only."""

    def __init__(self) -> None:
        from app.simulator.cabin import cabin_simulator
        self.cabin = cabin_simulator
        self.agent = None  # expensive initialization on the first real message

    def state(self) -> dict[str, Any]:
        return self.cabin.get_state()

    def memory(self, user_id: str) -> dict[str, Any] | None:
        from app.memory.service import get_climate_preference, get_hvac_preference
        from app.memory.store import get_memory_store

        store = get_memory_store()
        climate = get_climate_preference(store, user_id)
        hvac = get_hvac_preference(store, user_id)
        if climate is None and hvac is None:
            return None
        result = {"source": "LangGraph Store", "evidence": climate.evidence if climate else hvac.evidence}
        if climate is not None:
            result.update(temperature_c=climate.temperature_c, reason=climate.reason)
        if hvac is not None:
            result.update(fan_speed=hvac.fan_speed, circulation_mode=hvac.circulation_mode)
        return result

    def control(self, field: str, value: Any) -> dict[str, Any]:
        value = value_check(field, value)
        with self.cabin.lock:
            before = self.state()
            if field in FIXTURE_FIELDS:
                # Only simulated environment injection: never register as Agent tools.
                if field == "speed_kmh":
                    after = self.cabin.inject_speed_for_test(value)
                else:
                    from app.simulator.vehicle_simulator import vehicle_simulator
                    vehicle_simulator.set_telemetry(battery_soc=value)
                    after = self.state()
                outcome = {"success": True}
            else:
                from app.tools.vehicle import set_climate, set_windows
                from app.tools.cabin import set_fan_speed, set_air_circulation, set_front_defrost
                tool_by_field = {
                    "climate_temperature_c": (set_climate, {"temperature_c": value}),
                    "windows_open": (set_windows, {"is_open": value}),
                    "fan_speed": (set_fan_speed, {"level": value}),
                    "circulation_mode": (set_air_circulation, {"mode": value}),
                    "front_defrost": (set_front_defrost, {"enabled": value}),
                }
                tool, args = tool_by_field[field]
                outcome = tool.invoke(args)
                after = self.state()
            ok = bool(outcome.get("success", False))
            if not ok:
                detail = str(outcome.get("message") or outcome.get("error") or "车辆策略拒绝了操作")
            else:
                detail = "模拟驾驶输入已更新" if field in FIXTURE_FIELDS else "操作成功，安全策略与工具校验已执行"
            return {"ok": ok, "message": detail, "state": after,
                    "event": event("fixture" if field in FIXTURE_FIELDS else "manual", field,
                                   f"{before[field]} → {after[field]} · {detail}", "success" if ok else "denied")}

    def chat(self, message: str, user_id: str, thread_id: str) -> dict[str, Any]:
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from app.evaluation.trace import make_turn_trace
        from app.llm.telemetry import capture_model_calls
        if self.agent is None:
            from app.agent.graph import build_agent
            self.agent = build_agent(enable_services=True)
        started = time.monotonic()
        with capture_model_calls() as model_calls:
            output = self.agent.invoke(
                {"messages": [HumanMessage(content=message)]},
                config={"configurable": {"thread_id": json.dumps([user_id, thread_id], ensure_ascii=False)}, "recursion_limit": 24},
                context={"user_id": user_id},
            )
        elapsed = time.monotonic() - started
        messages = output.get("messages", [])
        start = next((i for i in range(len(messages)-1, -1, -1)
                      if isinstance(messages[i], HumanMessage) and messages[i].content == message), -1)
        current = messages[start+1:] if start >= 0 else messages
        turn_trace = make_turn_trace(current, message, thread_id, elapsed, model_calls=model_calls)
        intent = {
            "layer": turn_trace.intent_layer, "decision": turn_trace.intent_decision,
            "rule": turn_trace.intent_rule, "shadow": turn_trace.intent_shadow,
            "candidate": turn_trace.intent_candidate,
            "attempts": turn_trace.route_attempts,
            "policy": turn_trace.policy_decision,
            "model_requests": turn_trace.model_requests, "input_tokens": turn_trace.input_tokens,
            "output_tokens": turn_trace.output_tokens, "total_tokens": turn_trace.total_tokens,
            "cached_input_tokens": turn_trace.cached_input_tokens, "http_attempts": turn_trace.http_attempts,
            "latency_seconds": turn_trace.latency_seconds,
        }
        trace = []
        if turn_trace.intent_layer:
            labels = {"rule": "规则层", "context": "上下文层", "model": "模型兜底层"}
            detail = f"{intent['decision']} · 模型调用 {intent['model_requests']} 次"
            if intent["input_tokens"] is not None:
                detail += f" · 输入 {intent['input_tokens']} token"
            trace.append(event("intent", labels[intent["layer"]], detail))
        if turn_trace.model_fallback_reason == "fused_candidates_for_model":
            trace.append(event("intent", "TF-IDF + BGE", "校准分数各占 50%，候选意图已交由模型判断"))
        service_results = []
        reply = "Agent 本轮未产生文本回复，请检查执行轨迹。"
        for msg in current:
            if isinstance(msg, AIMessage):
                if msg.content:
                    reply = msg.content if isinstance(msg.content, str) else str(msg.content)
                hint = msg.response_metadata.get("comfort_hint")
                if hint:
                    trace.append(event("intent", "舒适需求识别", "已生成待确认建议" if hint["accepted"] else "需要进一步说明"))
                stop_reason = msg.response_metadata.get("harness_stop_reason")
                if stop_reason:
                    trace.append(event("harness_stop", stop_reason, reply, "denied"))
                for call in getattr(msg, "tool_calls", []) or []:
                    trace.append(event("tool_call", call.get("name", "tool"),
                                       json.dumps(call.get("args", {}), ensure_ascii=False), "info"))
            elif isinstance(msg, ToolMessage):
                if msg.name in SERVICE_INPUTS and isinstance(msg.artifact, dict):
                    service_results.append(msg.artifact)
                raw = msg.content
                try:
                    data = json.loads(raw) if isinstance(raw, str) else raw
                except (ValueError, TypeError):
                    data = {"message": str(raw)[:280]}
                if not isinstance(data, dict):
                    data = {"message": str(data)[:280]}
                denied = data.get("policy_allowed") is False or data.get("success") is False or "UNAUTHORIZED_ACTUATION" in str(data)
                detail = str(data.get("message") or data.get("error") or "已返回工具结果")
                reason = data.get("reason") or data.get("policy_rule")
                if denied and reason:
                    detail = f"{reason} · {detail}"
                status = "denied" if denied else "success"
                if msg.name in SERVICE_INPUTS and data.get("status") in {"clarify", "unavailable"}:
                    status = "info"
                trace.append(event("tool_result", msg.name or "tool_result", detail[:280], status))
        reply = _INLINE_CHAT_MARKUP.sub(lambda match: match[1] or match[2], reply)
        return {"reply": reply, "trace": trace, "state": self.state(), "memory_used": self.memory(user_id),
                "service_results": service_results, "intent": intent}


class WebService:
    def __init__(self, mode: str) -> None:
        if mode not in ("demo", "real"):
            raise ValueError("CABINPILOT_WEB_MODE 必须是 demo 或 real")
        self.mode = mode
        self.engine = DemoEngine() if mode == "demo" else RealEngine()
        self._lock = threading.RLock()
        self._chat_lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=120)

    def state(self) -> dict[str, Any]:
        with self._lock:
            return self.engine.state()

    def control(self, field: str, value: Any) -> dict[str, Any]:
        with self._lock:
            result = self.engine.control(field, value)
            self._events.appendleft(result["event"])
            return result

    def chat(self, message: str, user_id: str, thread_id: str) -> dict[str, Any]:
        # Real graph calls may take several seconds. Serialize their checkpoints
        # independently of manual control and vehicle state polling.
        work_lock = self._chat_lock if self.mode == "real" else self._lock
        with work_lock:
            result = self.engine.chat(message, user_id, thread_id)
            with self._lock:
                for item in reversed(result["trace"]):
                    self._events.appendleft(item)
        return result

    def memory(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self.engine.memory(user_id)

    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def evaluation(self, root: Path) -> dict[str, Any]:
        reports_dir = root / "evaluation_reports"
        vehicle_files = [*reports_dir.glob("eval_vehicle_*.json"), *reports_dir.glob("eval_v2_*.json")]
        coverage_files = (reports_dir / "coverage").glob("*/summary.json")
        final_runs = reports_dir / "final_eval"
        final_files = [
            *(final_runs.glob("*/main_*/summary.json")),
            *(final_runs.glob("*/annotated_*/summary.json")),
            *(final_runs.glob("*/authorization_active/active/summary.json")),
        ]
        files = sorted([*vehicle_files, *coverage_files, *final_files],
                       key=lambda path: path.stat().st_mtime, reverse=True)
        reports: list[dict[str, Any]] = []
        for file in files:
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                coverage = file.name == "summary.json"
                summary = data if coverage else data.get("summary", {})
                if not isinstance(summary, dict):
                    continue
                vehicle_summary = summary.get("vehicle", summary.get("v2"))
                if isinstance(vehicle_summary, dict):
                    summary = vehicle_summary
                reports.append({
                    "name": file.relative_to(reports_dir).parent.as_posix() if coverage else file.name,
                    "created_at": datetime.fromtimestamp(file.stat().st_mtime, timezone.utc).isoformat(),
                    "kind": "coverage" if coverage else "vehicle",
                    "summary": summary,
                })
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            if len(reports) == 10:
                break
        return {"latest": reports[0] if reports else None, "reports": reports}
