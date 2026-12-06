"""Determine the turn disposition and carry verified confirmation evidence."""
from __future__ import annotations

from copy import deepcopy
from typing import Literal

from langchain_core.messages import AIMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agent.decision import ActionCandidate, IntentCandidate
from app.agent.dialogue import TurnContext
from app.agent.routing import cancellation_requested, reset_requested
from app.memory.service import describe_preferences
from app.safety.confirmation import (
    CONSTRAINT_REPLY, has_conflicting_constraints, is_affirmative_reply,
    propose_comfort_followup, resolve_pending, revise_pending_temperature,
)


class PolicyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    disposition: Literal["guarded_tools", "reply", "request_confirmation", "clarify",
                         "save_preference", "forget_preference", "defer"]
    reason: str
    actions: list[ActionCandidate] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_dispatch(self):
        if bool(self.actions) != (self.disposition == "guarded_tools"):
            raise ValueError("Only guarded_tools may contain actions and it must contain at least one")
        return self


def policy_for(candidate: IntentCandidate, plan: dict, updates: dict) -> PolicyDecision:
    """The only local-plan dispatcher. Never dispatch an implicit action."""
    kind = plan["decision"]
    if candidate.status == "abstain":
        return PolicyDecision(disposition="defer", reason=candidate.abstain_reason)
    if updates.get("pending_action") or updates.get("pending_preference"):
        return PolicyDecision(
            disposition="request_confirmation" if (updates.get("pending_preference")
                or updates["pending_action"].get("kind") == "confirm_action") else "clarify",
            reason="server_owned_pending_proposal",
        )
    if candidate.actions:
        if candidate.explicitness != "explicit" and candidate.layer != "model":
            return PolicyDecision(disposition="clarify", reason="implicit_action_not_authorized")
        return PolicyDecision(disposition="guarded_tools", reason="requires_independent_authorization",
                              actions=candidate.actions)
    if kind in {"save_preference", "forget_preference"}:
        return PolicyDecision(disposition=kind, reason="validated_memory_command")
    if candidate.status == "clarify":
        return PolicyDecision(disposition="clarify", reason="missing_or_conflicting_information")
    return PolicyDecision(disposition="reply", reason="no_tool_execution_requested")


def plan_reply(kind: str, content: str, **extra) -> dict:
    return {"layer": "context", "decision": kind, "reply": content, **extra}


def resolve_session(turn: TurnContext) -> tuple[dict, dict] | None:
    """Consume exactly the prior scoped pending action. No model may confirm."""
    text = turn.text
    if text is None:
        return plan_reply("clarify", "请提供文字请求。"), {}
    if reset_requested(text):
        return plan_reply("reset", "本次对话已重置。"), {
            "history_start": turn.history_start + max(0, len(turn.messages) - 1),
            "allow_service_choice": False,
        }
    pending, preference, route = turn.pending_action, turn.pending_preference, turn.pending_route
    if cancellation_requested(text) and (pending or preference or route):
        return plan_reply("cancel", "已取消当前提议。"), {}
    confirmed = resolve_pending(pending, text, turn.user)
    if confirmed:
        prior_assistant = next((msg for msg in reversed(turn.messages[:-1]) if isinstance(msg, AIMessage)), None)
        proposal_id = pending.get("proposal_id") or (prior_assistant.id if prior_assistant else None)
        if proposal_id:
            return {"layer": "context", "decision": "confirm", "action": confirmed}, {
                "confirmed_action": confirmed,
                "confirmation_origin": {"proposal_id": proposal_id, "expires_at": turn.prior_deadline},
            }
        return plan_reply("clarify", "请重新说明你希望执行的操作。"), {}
    if has_conflicting_constraints(pending, text, turn.user):
        return plan_reply("clarify", CONSTRAINT_REPLY), {}
    revision = revise_pending_temperature(pending, text, turn.user)
    if revision:
        replacement, question = revision
        return plan_reply("clarify", question), {"pending_action": replacement}
    if preference and is_affirmative_reply(text):
        changes, evidence = preference
        return {"layer": "context", "decision": "save_preference", "save_changes": changes,
                "evidence": evidence}, {}
    return None


def comfort_proposal(need: str, *, user: str, reference: dict, temperature: float | None):
    """Server computes a recommendation; semantic backends cannot set its value."""
    if need == "temperature_target":
        return {"user_id": user, "kind": "temperature_target", "action": None}, "你希望把空调设为多少度？"
    if need not in {"cooler", "warmer", "fresh_air", "defog", "less_fan"}:
        return None
    return propose_comfort_followup(need, user, reference, temperature)


def memory_proposal(candidate):
    """A model-inferred preference never writes silently."""
    if candidate is None:
        return None, "如需保存长期偏好，请明确告诉我座舱设置。"
    return deepcopy(candidate), f"要把「{describe_preferences(candidate[0])}」保存为长期偏好吗？"


def model_policy(candidate: IntentCandidate, *, pending=False, clarify=False) -> PolicyDecision:
    if pending:
        return PolicyDecision(disposition="request_confirmation", reason="server_owned_pending_proposal")
    if clarify or candidate.status != "candidate":
        return PolicyDecision(disposition="clarify", reason="unresolved_model_proposal")
    if candidate.actions and candidate.explicitness in {"implicit", "statement"}:
        return PolicyDecision(disposition="clarify", reason="implicit_action_not_authorized")
    if candidate.actions:
        return PolicyDecision(disposition="guarded_tools", reason="requires_independent_authorization",
                              actions=candidate.actions)
    return PolicyDecision(disposition="reply", reason="no_tool_execution_requested")
