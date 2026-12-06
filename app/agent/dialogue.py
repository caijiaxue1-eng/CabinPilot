"""Shared dialogue state service, independent of prediction and execution."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage

from app.agent.routing import current_results
from app.evaluation.trace import decode_tool_content
from app.safety.authorization import ACTUATORS
from app.services.contracts import SERVICE_INPUTS

DIALOGUE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class TurnContext:
    """Snapshot accessors return copies; routers cannot mutate persisted state."""
    user: str
    fresh: bool
    history_start: int
    _messages: tuple
    _reference: dict[str, Any]
    _preferences: dict[str, Any]
    _focus: dict | None
    _pending_action: dict | None
    _pending_preference: tuple | None
    _pending_route: dict | None
    deadline: float
    prior_deadline: float

    @property
    def messages(self):
        return deepcopy(self._messages)

    @property
    def reference(self):
        return deepcopy(self._reference)

    @property
    def preferences(self):
        return deepcopy(self._preferences)

    @property
    def focus(self):
        return deepcopy(self._focus)

    @property
    def pending_action(self):
        return deepcopy(self._pending_action)

    @property
    def pending_preference(self):
        return deepcopy(self._pending_preference)

    @property
    def pending_route(self):
        return deepcopy(self._pending_route)

    @property
    def text(self) -> str | None:
        latest = self._messages[-1] if self._messages else None
        return latest.content if isinstance(latest, HumanMessage) and isinstance(latest.content, str) else None

    def state_patch(self) -> dict:
        return {
            "reference_state": deepcopy(self.reference), "history_start": self.history_start, "turn_owner": self.user,
            "followup_deadline": self.deadline, "pending_action": None, "confirmed_action": None,
            "confirmation_origin": None,
            "pending_preference": None, "pending_route": None, "allow_service_choice": self.fresh,
            "device_focus": None, "task_state": {},
            "dialogue_version": DIALOGUE_SCHEMA_VERSION,
            "dialogue_snapshot": {
                "user_id": self.user, "valid": self.fresh, "history_start": self.history_start,
                "reference_state": deepcopy(self.reference), "device_focus": deepcopy(self.focus),
                "preferences": deepcopy(self.preferences), "pending_action": deepcopy(self.pending_action),
                "pending_preference": deepcopy(self.pending_preference), "pending_route": deepcopy(self.pending_route),
            },
        }


def begin_dialogue(state: dict, *, user: str, now: float, timeout: float,
                   reference: dict, preferences: dict) -> TurnContext:
    """Owner/TTL checking is centralized; old checkpoints fail closed for follow-ups."""
    messages = state.get("messages", [])
    fresh = (state.get("dialogue_version") == DIALOGUE_SCHEMA_VERSION
             and state.get("turn_owner") == user and now < state.get("followup_deadline", 0))
    start = state.get("history_start", 0) if fresh else max(0, len(messages) - 1)
    if not isinstance(start, int) or not 0 <= start <= len(messages):
        fresh, start = False, max(0, len(messages) - 1)
    focus = state.get("device_focus") if fresh else None
    if focus and (focus.get("user_id") != user or focus.get("source") != "verified_tool_result"):
        focus = None
    return TurnContext(user, fresh, start, tuple(deepcopy(messages[start:])), deepcopy(reference),
                       deepcopy(preferences), deepcopy(focus),
                       deepcopy(state.get("pending_action")) if fresh else None,
                       deepcopy(state.get("pending_preference")) if fresh else None,
                       deepcopy(state.get("pending_route")) if fresh else None, now + timeout,
                       state["followup_deadline"] if fresh else 0.0)


def finish_dialogue(state: dict) -> dict:
    messages = state["messages"]
    user_message = next((message for message in reversed(messages) if isinstance(message, HumanMessage)), None)
    turn_id = user_message.id if user_message is not None else None
    decision = state["intent"]
    results = current_results(messages)
    actions = [action for action, _ in results]
    focus = None
    statuses = []
    for action, message in results:
        raw = decode_tool_content(message.content)
        raw = raw if isinstance(raw, dict) else {}
        statuses.append("blocked" if message.status == "error" else raw.get("status", "ok" if raw.get("success", True) else "failed"))
        if (len(results) == 1 and action["name"] in ACTUATORS and message.status != "error"
                and raw.get("success") is True and raw.get("validator_passed") is True):
            focus = {"tool": action["name"], "turn_id": turn_id, "user_id": state["turn_owner"],
                     "slots": action["args"], "source": "verified_tool_result"}

    if (state.get("pending_action") or state.get("pending_preference") or state.get("pending_route")
            or any(result in {"clarify", "handoff"} for result in statuses)):
        status = "waiting"
    elif any(result not in {"ok"} for result in statuses):
        status = "partial" if "ok" in statuses else "blocked"
    elif decision["decision"] in {"clarify", "reset", "cancel"}:
        status = decision["decision"]
    elif not results and decision.get("policy", {}).get("disposition") == "clarify":
        status = "clarify"
    elif not results and decision["layer"] == "model":
        status = "responded"
    else:
        status = "completed"

    sources = decision.get("slot_sources", {})
    default_source = {"rule": "user_text", "context": "resolved_context", "model": "model"}[decision["layer"]]
    domain = "mixed" if len({a["name"] in SERVICE_INPUTS for a in actions}) > 1 else (
        "services" if any(a["name"] in SERVICE_INPUTS for a in actions) else (
            "vehicle" if any(a["name"] in ACTUATORS for a in actions) or state.get("pending_action") else decision["decision"]
        )
    )
    slots = [{"name": action["name"], "slots": {
        key: {"value": value, "source": sources.get(key, sources.get("target", default_source))}
        for key, value in action["args"].items()
    }} for action in actions]
    return {"device_focus": focus, "task_state": {
        "turn_id": turn_id, "domain": domain, "status": status,
        "actions": slots, "pending_action": state.get("pending_action"),
        "pending_preference": bool(state.get("pending_preference")), "pending_route": bool(state.get("pending_route")),
    }}
