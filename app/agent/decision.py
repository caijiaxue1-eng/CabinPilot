"""Phase-1 contracts: predictions are evidence, not permission to execute."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Layer = Literal["rule", "context", "model"]
Status = Literal["candidate", "clarify", "abstain"]
Explicitness = Literal["explicit", "implicit", "statement", "unknown"]


class ActionCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    args: dict[str, Any]


class IntentCandidate(BaseModel):
    """JSON-safe result shared by all routers. No authorization/confirmation flag."""
    model_config = ConfigDict(extra="forbid")
    layer: Layer
    status: Status
    intent: str | None = None
    explicitness: Explicitness = "unknown"
    actions: list[ActionCandidate] = Field(default_factory=list)
    slots: dict[str, Any] = Field(default_factory=dict)
    slot_sources: dict[str, str] = Field(default_factory=dict)
    constraints: list[dict[str, str]] = Field(default_factory=list)
    score: float | None = Field(default=None, ge=0, le=1)
    score_kind: Literal["similarity", "probability"] | None = None
    abstain_reason: str | None = None

    @model_validator(mode="after")
    def validate_outcome(self):
        if self.status == "abstain":
            if not self.abstain_reason or self.actions or self.intent:
                raise ValueError("Abstention must explain why, without executable actions or intent")
        elif not self.intent or self.abstain_reason is not None:
            raise ValueError("A non-abstaining decision needs an intent, without an abstention reason")
        if (self.score is None) != (self.score_kind is None):
            raise ValueError("A score needs its measurement type")
        if self.status == "clarify" and self.actions:
            raise ValueError("A clarification must not contain executable actions")
        return self


class RouteAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stage: Literal["session", "rule", "context", "model"]
    status: Status
    reason: str


def abstain(layer: Layer, reason: str) -> IntentCandidate:
    return IntentCandidate(layer=layer, status="abstain", abstain_reason=reason)


def attempt(stage, status, reason) -> dict:
    return RouteAttempt(stage=stage, status=status, reason=reason).model_dump(mode="json")


def from_local_plan(plan: dict, *, constraints: list[dict[str, str]]) -> IntentCandidate:
    """Normalize existing deterministic parser results without changing their semantics."""
    kind = plan["decision"]
    layer = plan["layer"]
    if kind == "model":
        return abstain(layer, "awaiting_llm")
    actions = plan.get("actions") or ([plan["action"]] if plan.get("action") else [])
    semantic = plan.get("semantic") or {}
    need = plan.get("comfort_need")
    label = ("comfort." + need if need else "compound" if len(actions) > 1
             else actions[0]["name"] if actions else kind)
    status = "clarify" if kind == "clarify" and not need else "candidate"
    explicitness = ("implicit" if need else "explicit" if actions or kind in {
        "save_preference", "forget_preference", "reset", "cancel", "keep_state"
    } else "statement" if kind == "greeting" else "unknown")
    slots = ({key: value for key, value in actions[0]["args"].items()} if len(actions) == 1 else
             {a["name"]: a["args"] for a in actions})
    if plan.get("save_changes"):
        slots["preference_updates"] = plan["save_changes"]
    return IntentCandidate(layer=layer, status=status, intent=label, explicitness=explicitness,
                           actions=actions, slots=slots, slot_sources=plan.get("slot_sources", {}),
                           constraints=constraints, score=semantic.get("score") if need else None,
                           score_kind="similarity" if need and semantic.get("score") is not None else None)


def from_model_calls(calls, *, constraints: list[dict[str, str]], label: str | None = None,
                     explicitness: Explicitness = "unknown", status: Status = "candidate") -> IntentCandidate:
    actions = [{"name": c["name"], "args": c["args"]} for c in calls]
    if status == "abstain":
        return abstain("model", "invalid_or_unresolved_output")
    intent = label or ("compound" if len(actions) > 1 else actions[0]["name"] if actions else "conversation.reply")
    slots = actions[0]["args"] if len(actions) == 1 else {a["name"]: a["args"] for a in actions}
    return IntentCandidate(layer="model", status=status, intent=intent, explicitness=explicitness,
                           actions=actions, slots=slots, constraints=constraints)
