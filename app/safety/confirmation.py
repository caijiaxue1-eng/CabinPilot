"""Server-owned clarification and confirmation, scoped to the next user turn."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal, NotRequired, TypedDict

from app.safety.authorization import ACTUATORS, needs_temperature_target, temperature_reply
from app.simulator.safety_policy import WINDOW_OPEN_RESTRICTION_SPEED_KMH


ComfortNeed = Literal["cooler", "warmer", "fresh_air", "defog", "less_fan"]
CONSTRAINT_REPLY = "刚才的建议未执行。请告诉我你希望调整哪些设备，以及具体目标。"


class CabinAction(TypedDict):
    name: str
    args: dict[str, Any]


class PendingAction(TypedDict):
    user_id: str
    kind: Literal["temperature_target", "confirm_action"]
    action: CabinAction | None
    proposal_id: NotRequired[str]


_FOLLOW_SUGGESTION = r"(?:按(?:照)?(?:你说的|刚才的建议|上面的建议|上一条建议)(?:来|执行|操作)(?:吧)?)"
_AGREE = re.compile(
    rf"(?:(?:好(?:的)?|可以|同意|确认)(?:请?(?:执行|(?:那就|就)?{_FOLLOW_SUGGESTION}))?"
    rf"|(?:请|那就|就)?{_FOLLOW_SUGGESTION})"
)
_ADJUST = re.compile(r"(?:好(?:的)?|可以)?(?:请?调吧|(?:就)?按你说的调)")
_OPEN = re.compile(r"(?:好(?:的)?|可以)?(?:请?(?:打开|开)吧|就照刚才说的开吧)")
_HOT = re.compile(r"(?:(?:今天|现在|车里|车内|我))*?(?:感觉|觉得)?(?:有点|有些|很|太|好|挺)?热(?:了)?")
_COLD = re.compile(r"(?:(?:今天|现在|车里|车内|我))*?(?:感觉|觉得)?(?:有点|有些|很|太|好|挺)?冷(?:了)?")
_STUFFY = re.compile(r"(?:车里|车内|座舱里)(?:感觉|觉得)?(?:有点|有些|很|太|好|挺)?闷(?:了)?")
_FOG = re.compile(r"(?:我看|我觉得|我感觉)?(?:前挡风?|前窗|挡风玻璃|前挡玻璃)(?:玻璃)?(?:好像|似乎|有点|已经)?(?:起雾|有雾|蒙雾)(?:了)?")


_CONFIRM_WITH_CONSTRAINTS = re.compile(r"^(.+?)(?:不过|但是|但|前提是)(.+)$")
_KEEP_DEVICE = re.compile(
    r"(?:(?P<subject>风量|风扇|车窗|空调温度|温度|循环模式|循环|前挡风除雾|除雾)"
    r"(?:不要变|别变|不变|别动|不要动|别改|保持不变|维持原样|保持原样)"
    r"|(?:别动|不要动|不要改|别改|保持)(?P<object>风量|风扇|车窗|空调温度|温度|循环模式|循环|前挡风除雾|除雾))"
)
_DEVICE_FIELDS = {
    "风量": "fan_speed", "风扇": "fan_speed", "车窗": "windows_open",
    "空调温度": "climate_temperature_c", "温度": "climate_temperature_c",
    "循环模式": "circulation_mode", "循环": "circulation_mode",
    "前挡风除雾": "front_defrost", "除雾": "front_defrost",
}
_REVISION = re.compile(r"(?:改成|改为|换成|换到)(.+)")


# A neutral "好的" can be conversational. Handle only explicit confirmations
# here when there is no action the user can confirm.
def is_affirmative_reply(text: str) -> bool:
    return bool(_AGREE.fullmatch(re.sub(r"[,，。！!]+", "", _compact(text))))


def is_explicit_confirmation(text: str) -> bool:
    answer = unicodedata.normalize("NFKC", text).strip().rstrip("。! ")
    return answer in {"确认", "确认执行", "同意执行"}


def references_prior_action(text: str) -> bool:
    answer = re.sub(r"[,，。！!]+", "", _compact(text))
    return bool(_ADJUST.fullmatch(answer) or _OPEN.fullmatch(answer))


def resolve_pending(pending: PendingAction | None, text: str, user_id: str) -> CabinAction | None:
    """Resolve one immediately preceding proposal owned by this user and thread."""
    if not pending or pending["user_id"] != user_id:
        return None
    if pending["kind"] == "temperature_target":
        target = temperature_reply(text)
        return {"name": "set_climate", "args": {"temperature_c": target}} if target is not None else None

    action = pending["action"]
    if action is None:
        return None
    answer = _compact(text).rstrip(",，。！!;；")
    constrained = _CONFIRM_WITH_CONSTRAINTS.fullmatch(answer)
    if constrained:
        answer, restrictions = constrained.groups()
        answer = answer.rstrip(",，、;；")
        if not _keeps_other_devices(restrictions, action):
            return None
    return action if _accepts_proposal(answer, action) else None


def _accepts_proposal(answer: str, action: CabinAction) -> bool:
    answer = re.sub(r"[,，。！!]+", "", answer)
    if _AGREE.fullmatch(answer) or answer == "嗯呢":
        return True
    if action["name"] == "set_climate":
        return bool(_ADJUST.fullmatch(answer))
    return (
        action["name"] == "set_windows" and action["args"] == {"is_open": True}
        and bool(_OPEN.fullmatch(answer))
    )


def has_conflicting_constraints(pending: PendingAction | None, text: str, user_id: str) -> bool:
    """Identify an otherwise affirmative reply with constraints we cannot honor."""
    if not pending or pending["user_id"] != user_id or not pending["action"]:
        return False
    match = _CONFIRM_WITH_CONSTRAINTS.fullmatch(_compact(text).rstrip(",，。！!;；"))
    if not match:
        return False
    answer, restrictions = match.groups()
    return _accepts_proposal(answer.rstrip(",，、;；"), pending["action"]) and not _keeps_other_devices(
        restrictions, pending["action"],
    )


def _compact(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).strip()
    return re.sub(r"\s+", "", normalized)


def _keeps_other_devices(text: str, action: CabinAction) -> bool:
    _, changed_field = ACTUATORS[action["name"]]
    for clause in re.split(r"[、,;]|而且|并且|同时", text):
        match = _KEEP_DEVICE.fullmatch(clause)
        if match is None or _DEVICE_FIELDS[match["subject"] or match["object"]] == changed_field:
            return False
    return True


def observed_keep_constraints(text: str) -> list[dict[str, str]]:
    """Diagnostic evidence only; never use this partial extraction as authorization."""
    constraints = []
    for clause in re.split(r"[,，、;；。]|不过|但是|但|而且|并且|同时", _compact(text)):
        match = _KEEP_DEVICE.fullmatch(clause.rstrip("！!"))
        if match:
            constraints.append({"kind": "preserve", "field": _DEVICE_FIELDS[match["subject"] or match["object"]],
                                "source": "user_text"})
    return constraints


def _proposal(user_id: str, action: CabinAction, question: str) -> tuple[PendingAction, str]:
    return {"user_id": user_id, "kind": "confirm_action", "action": action}, question


def revise_pending_temperature(
    pending: PendingAction | None, text: str, user_id: str,
) -> tuple[PendingAction, str] | None:
    """A short revision replaces the proposal. It still needs confirmation."""
    if not pending or pending["user_id"] != user_id or not pending["action"]:
        return None
    if pending["action"]["name"] != "set_climate":
        return None
    match = _REVISION.fullmatch(_compact(text).rstrip("。!"))
    target = temperature_reply(match[1]) if match else None
    if target is None:
        return None
    action = {"name": "set_climate", "args": {"temperature_c": target}}
    return _proposal(user_id, action, f"改为 {target:g}℃，确认调整吗？")


def propose_comfort_followup(
    need: ComfortNeed, user_id: str, vehicle: dict[str, Any], temperature_preference: float | None,
) -> tuple[PendingAction, str] | None:
    """Compute the target in Python from the simulator and saved preference."""
    current = vehicle["climate_temperature_c"]
    if need == "cooler" and current > 16:
        value = max(16, current - 1)
        action = {"name": "set_climate", "args": {"temperature_c": value}}
        return _proposal(user_id, action, f"要把空调设为 {value:g}℃ 吗？")
    if need == "warmer" and current < 32:
        value = min(32, current + 1)
        if temperature_preference is not None and current < temperature_preference <= 32:
            value = temperature_preference
        action = {"name": "set_climate", "args": {"temperature_c": value}}
        return _proposal(user_id, action, f"要把空调调暖到 {value:g}℃ 吗？")
    if need == "fresh_air":
        if vehicle["speed_kmh"] < WINDOW_OPEN_RESTRICTION_SPEED_KMH and not vehicle["windows_open"]:
            action = {"name": "set_windows", "args": {"is_open": True}}
            return _proposal(user_id, action, "要打开车窗透气吗？")
        if vehicle["circulation_mode"] != "outer":
            action = {"name": "set_air_circulation", "args": {"mode": "outer"}}
            return _proposal(user_id, action, "要切换到外循环吗？")
    if need == "defog" and vehicle.get("front_defrost") is False:
        action = {"name": "set_front_defrost", "args": {"enabled": True}}
        return _proposal(user_id, action, "需要我打开前挡风除雾吗？")
    if need == "less_fan" and vehicle.get("fan_speed", 0) > 0:
        value = vehicle["fan_speed"] - 1
        action = {"name": "set_fan_speed", "args": {"level": value}}
        return _proposal(user_id, action, f"要把风量调小到 {value} 档吗？")
    return None


def detect_followup(text: str, temperature_preference: float | None, *, extended: bool = True):
    """Recognize a finite set of requests, leaving recommendation/confirmation to Policy."""
    if needs_temperature_target(text, temperature_preference):
        return "temperature_target"
    statement = unicodedata.normalize("NFKC", text).strip().rstrip("。! ")
    patterns = [(_HOT, "cooler"), (_COLD, "warmer"), (_STUFFY, "fresh_air")]
    if extended:
        patterns.append((_FOG, "defog"))
    for pattern, need in patterns:
        if pattern.fullmatch(statement):
            return need
    return None


def propose_followup(
    text: str, user_id: str, vehicle: dict[str, Any], temperature_preference: float | None,
    *, extended: bool = True,
) -> tuple[PendingAction, str] | None:
    """Compatibility helper for existing callers; Policy uses detection separately."""
    need = detect_followup(text, temperature_preference, extended=extended)
    if need == "temperature_target":
        return {"user_id": user_id, "kind": "temperature_target", "action": None}, "你希望把空调设为多少度？"
    return propose_comfort_followup(need, user_id, vehicle, temperature_preference) if need else None
