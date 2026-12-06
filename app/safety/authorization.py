"""Extract and validate explicit user evidence before a cabin action is dispatched."""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

READ_TOOLS = {"get_vehicle_state", "get_cabin_environment"}
ACTUATORS = {
    "set_climate": ("temperature_c", "climate_temperature_c"),
    "set_fan_speed": ("level", "fan_speed"),
    "set_air_circulation": ("mode", "circulation_mode"),
    "set_front_defrost": ("enabled", "front_defrost"),
    "set_windows": ("is_open", "windows_open"),
}

_TEMP = r"(?:(?:车内|座舱|车里|车上)的?)?(?:空调(?:的?(?:目标温度|目标|温度))?|(?:目标)?温度)|冷气|暖气"
_FAN = r"(?:空调|出风)?(?:风量|风速|风力|风扇|鼓风机)"
_WINDOW = r"车窗|窗户|窗子|窗缝|窗"
_DEFROST = r"(?:(?:前挡风?(?:玻璃)?|前风挡|挡风玻璃)的?)?(?:除雾|除霜)(?:模式|功能)?"
_CIRCULATION = r"[内外]循环"
_DOMAINS = {
    "set_climate": re.compile(_TEMP),
    "set_fan_speed": re.compile(_FAN),
    "set_air_circulation": re.compile(_CIRCULATION + r"|循环模式"),
    "set_front_defrost": re.compile(_DEFROST),
    "set_windows": re.compile(_WINDOW),
}
_CLAUSE_SPLIT = re.compile(r"([,，。;；！!？?\n]+|并且|而且|然后|同时|并(?=把|将|请|切|开|关|调|设|换|改)|不然)")
_NEGATIVE = re.compile(r"不要|别|不能|不准|不许|禁止|无需|不用|不必|不变|不动|不调|不改|不开|不关|不设|不切|不想|不希望|暂缓|保持原样|维持原样")
_CANCEL_CLAUSE = re.compile(r"(?:还是|先)?(?:算了|取消(?:操作)?|(?:别|不要|不用)(?:这么做|那么做|操作|执行))(?:了|吧)?")
_CONDITIONAL = re.compile(r"^(?:(?:先|请)?(?:如果|假如|假设|要是|一旦|等到|只要|除非|万一))")
_META = re.compile(r"^(?:(?:请|帮我|请帮我)?(?:解释|分析|举例|造句|假设|介绍|翻译|转述|复述|引用|告诉我|我想问|模拟|演示)|(?:他|她|别人|乘客|副驾|同事)(?:刚才|刚刚)?(?:说|问))")
_QUESTION = re.compile(r"怎么|如何|为什么|什么|多少|几档|几度|是否|是不是|能否|可不可以|有没有")
_PREFERENCE = re.compile(r"记住|记牢|默认|长期|习惯|偏好|平时|以后|一直|通常|每次")
_PREFERENCE_REFERENCE = re.compile(r"保存|记住|习惯|偏好|默认")
_PREFERENCE_STATEMENT = re.compile(r"^(?:请(?:帮我|你)?|帮我)?(?:记住|记牢|忘掉|忘记|删除|清除|从今以后|以后|长期|今后|平时|我(?:以后|长期|平时|习惯|通常|默认|喜欢|偏好|想让你记住)|把(?:我(?:的|保存的|记住的))?.{0,10}(?:偏好|默认)(?:改|调|设|换))")
_PREFIX = re.compile(r"^(?:仅这一次|这次明确|这一次|这次|改成(?=把|将)|现在|接着|先|再|重新|还是|只|但|那就|那|咱们(?:就)?|请|可以(?=帮我|给我|请)|能不能(?=帮我|给我)|能(?=帮我|给我)|你(?=能|可以|帮忙)|帮我|帮忙|给我|麻烦(?:你)?)+")
_REQUEST_FILLER = r"(?:给我|帮我|麻烦(?:你)?)?"
_DIGITS = "零〇一二两三四五六七八九"
_NUM = rf"(?:[+-]?(?:\d+(?:\.\d+)?|\.\d+)|负?[{_DIGITS}十]+(?:点[{_DIGITS}]+)?)"
_DEGREE = r"(?:摄氏度|度|°[cC]?)"
_SET = r"(?:调(?:整)?(?:改)?(?:到|成|为|至)|设(?:置|定)?(?:到|成|为|至|在)?|定(?:到|在|为)|改(?:到|成|为|至)|换(?:到|成|为)|调整)"
_CLIMATE_ON_TARGET = r"(?:(?:把|将)?(?:空调|冷气|暖气)(?:打开|开启|开)|(?:打开|开启|开)(?:空调|冷气|暖气))(?:到|至)"
_OPEN = r"(?:打开|开启|启动|启用|降下|放下|开)"
_CLOSE = r"(?:关掉|关上|关闭|关了|关|停止|取消|升起|升上)"
_SW = r"(?:从)?(?:内循环|外循环)?(?:切换|调整|调|切|改变|更改|改|换)(?:到|成|为|至)?"
_RELATIVE = r"(?:再|继续|稍微|往上|往下)?(?:调整|调|升|降|提)?(?P<direction>增加|减少|高|低|大|小|多|少|升|降|加|减)(?P<delta>" + _NUM + r"|一点|一些|些)?"
_TEMP_TARGET = re.compile(
    rf"(?:(?:把|将)?(?:{_TEMP}){_REQUEST_FILLER}(?:再|继续)?{_SET}"
    rf"|{_SET}(?:把|将)?(?:{_TEMP})(?:到|成|为)?|{_CLIMATE_ON_TARGET})"
    rf"\s*(?P<target>{_NUM})\s*{_DEGREE}"
)
_FAN_PREFERRED = re.compile(rf"(?:按(?:照)?[\w]{{0,18}}(?:调(?:整)?|设(?:置|定)|恢复)(?:{_FAN})|(?:把|将)?(?:{_FAN})(?:{_SET}|恢复到|调回)[\w]{{0,18}})")
_CIRCULATION_PREFERRED = re.compile(r"(?:按(?:照)?[\w]{0,18}(?:调(?:整)?|切换|设置|恢复)(?:空气循环|循环模式|循环)|(?:把|将)?(?:空气循环|循环模式|循环)(?:调到|设为|改为|切换到|恢复到)[\w]{0,18})")
_FAN_TARGET = re.compile(rf"(?:(?:把|将|给)?(?:{_FAN}){_REQUEST_FILLER}(?:再|继续)?(?:{_SET}|开到|开成|上到)?|{_SET}(?:把|将)?(?:{_FAN})(?:到|成|为)?|(?:把|将)风亮{_SET})\s*第?\s*(?P<target>{_NUM})\s*(?:档|挡)")
_TEMP_TOPIC = re.compile(rf"(?:(?:把|将)?(?:{_TEMP})(?:调(?:整)?(?:一下)?|设(?:置|定)?|改(?:一下)?)|(?:调(?:整)?(?:一下)?|设(?:置|定)?|改(?:一下)?)(?:{_TEMP})(?:一下)?)")
_TEMP_PREFERRED = re.compile(rf"(?:按(?:照)?[\w]{{0,18}}(?:调(?:整)?|设(?:置|定)|恢复)(?:{_TEMP})|(?:把|将)?(?:{_TEMP})(?:{_SET}|恢复到|调回)[\w]{{0,18}})")
_SAVED_TEMP_REFERENCE = r"(?:我(?:平时)?(?:喜欢|习惯|常用|用|默认|保存好?)的|我的(?:默认|常用|偏好)?|已保存的)(?:空调|车内|座舱)?(?:温度|温度偏好)"
_SET_TO_SAVED_TEMP = re.compile(
    rf"(?:(?:把|将)?(?:{_TEMP}))?(?:{_SET}|调回|恢复到){_SAVED_TEMP_REFERENCE}"
    rf"|按(?:照)?{_SAVED_TEMP_REFERENCE}(?:调|调整|设置|来)(?:{_TEMP})?"
)
_OUTER_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』"}
_ELLIPTICAL_TARGET = re.compile(rf"{_SET}\s*(?P<target>{_NUM})\s*{_DEGREE}")
_TEMP_VALUE = re.compile(rf"(?P<target>{_NUM})\s*{_DEGREE}")
_CURRENT_AND_DEFAULT = re.compile(
    rf"(?:今天|本次|这次)(?:把|将)?(?:空调(?:温度)?)?{_SET}\s*(?P<current>{_NUM})\s*{_DEGREE}"
    rf"\s*[,;]\s*(?:从今|从此)?以后(?:的)?(?:空调(?:温度)?)?默认(?:设为|为|是)?"
    rf"\s*(?P<preferred>{_NUM})\s*{_DEGREE}[。!]*"
)
_TEMP_RELATIVE = re.compile(rf"(?:(?:把|将)?(?:{_TEMP}))?{_RELATIVE}\s*(?:{_DEGREE})?")
_FAN_RELATIVE = re.compile(rf"(?:(?:把|将)?(?:{_FAN}))?{_RELATIVE}\s*(?:档|挡)?")
_WINDOW_PATTERNS = {
    value: re.compile(rf"(?:(?:{verb})(?:{_WINDOW})|(?:把|将)?(?:{_WINDOW}){_REQUEST_FILLER}(?:再)?(?:{verb}))")
    for value, verb in ((True, f"{_OPEN}|放下来|降下来"), (False, f"{_CLOSE}|关好|关严"))
}
_CLOSE_WINDOW_VARIANT = re.compile(
    rf"(?:把|将)(?:{_WINDOW})升上去关严|(?:把|将|让)(?:两侧|两边|全部|所有)(?:的)?(?:{_WINDOW})(?:都)?升到底"
)
_DEFROST_PATTERNS = {
    value: re.compile(rf"(?:(?:{verb})(?:{_DEFROST})|(?:把|将)?(?:{_DEFROST}){_REQUEST_FILLER}(?:再)?(?:{verb}))(?:一下)?")
    for value, verb in ((True, f"{_OPEN}|开起来"), (False, _CLOSE))
}
_CIRCULATION_TARGET = re.compile(
    rf"(?:(?:把|将)?(?:空调|空气循环|循环模式|循环)?{_SW}|用|使用|启用)(?P<target>{_CIRCULATION})(?:模式)?"
)
_POLITE_END = re.compile(r"(?:多谢|谢谢(?:你)?|辛苦(?:了|啦)?)")
_FAN_ADJUSTMENT = re.compile(rf"(?:把|将)(?:{_FAN})(?:往上|向上|往下|向下)拨")
_FAN_END = re.compile(rf"(?:最后)?停在第?(?P<target>{_NUM})[挡档]")
_WINDOW_LEAK = re.compile(rf"(?:{_WINDOW})(?:在)?漏风(?:了)?")
_WINDOW_CLOSE_REFERENCE = re.compile(r"(?:把|将)它(?:彻底|完全)?(?:关好|关严|关闭|关上)")
_DIRECT_ACTION_HINT = re.compile(
    r"^(?:把|将|让).+(?:打开|开启|关闭|关上|关好|设(?:置|定|为|到)|定[在到为]|调|拨|切换|放下|升起)"
    r"|^(?:打开|开启|关闭|关上|调节|设置|切换|放下|关好)"
    r"|(?:帮我|给我|麻烦(?:你)?)(?:再|稍微)?(?:打开|开起来|开启|关|设|调|切|拨)"
)
_AMBIGUOUS_ACTION = re.compile(
    r"""[“”‘’"「」『』]|或者|还是|以上|以下|左右|后再|之后|等会|只不过|适合|应该|吗$|么$"""
)
_KEEP_MEMORY_ONLY = re.compile(
    r"(?:长期|已保存|保存的|长期的)(?:空调)?温度(?:设定|设置|偏好)(?:留着|保持|维持)?不变"
    r"|(?:不改变|不要改变|别改)(?:我的)?(?:长期|已保存的)(?:温度|空调温度)?偏好"
)
_WINDOW_STATE_COMMENT = re.compile(r"(?:(?:我说)?现在车速(?:不快了|低了|降了)|现在降速到\d{1,3}(?:公里每小时)?了|高速了)")


@dataclass(frozen=True)
class Authorization:
    allowed: bool
    reason: str
    relative_reference: tuple[str, float] | None = None


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        pass
    negative = value.startswith("负")
    whole, _, fraction = value.removeprefix("负").partition("点")
    digits = {char: ix for ix, char in enumerate("零一二三四五六七八九")}
    digits.update(〇=0, 两=2)
    if "十" in whole:
        high, _, low = whole.partition("十")
        if (high and high not in digits) or (low and low not in digits):
            return None
        amount = 10 * (digits[high] if high else 1) + digits.get(low, 0)
    elif len(whole) == 1:
        amount = digits[whole]
    else:
        return None
    decimal = float("0." + "".join(str(digits[c]) for c in fraction)) if fraction else 0.0
    return float((-1 if negative else 1) * (amount + decimal))


def _clauses(text: str):
    text = unicodedata.normalize("NFKC", text).strip()
    closing_quote = _OUTER_QUOTES.get(text[:1])
    if closing_quote is not None:
        # Accept a standalone command pasted with an outer quote, including an
        # unmatched opening quote. Keep sentence boundaries and question marks.
        unwrapped = re.sub(rf"{re.escape(closing_quote)}(?=[。!?]*$)", "", text[1:]).strip()
        unwrapped_parts = _CLAUSE_SPLIT.split(unwrapped)
        if len(unwrapped_parts) == 1 or (len(unwrapped_parts) == 3 and not unwrapped_parts[-1].strip()):
            text = unwrapped
    parts = _CLAUSE_SPLIT.split(text)
    for index in range(0, len(parts), 2):
        body = parts[index].strip()
        if body:
            punctuation = parts[index + 1] if index + 1 < len(parts) else ""
            yield body, "?" in punctuation


def _command(body: str, questioned: bool) -> str:
    # A help request and an "好吗" suffix convey an imperative in the supported forms.
    relative_polite = bool(re.search(r"行吗$", body) and (
        _TEMP_RELATIVE.fullmatch(_PREFIX.sub("", body[:-2]))
        or _FAN_RELATIVE.fullmatch(_PREFIX.sub("", body[:-2]))
    ))
    polite = relative_polite or bool(re.search(r"(?:可以|能|能不能|麻烦).*(?:帮我|给我)|^请?(?:帮我|给我)|好吗$|好不好$", body))
    if _QUESTION.search(body) or _META.match(body) or (questioned and not polite):
        return ""
    body = re.sub(r"(?:好吗|好不好|行吗|吗|吧)$" if polite else r"吧$", "", body)
    body = _PREFIX.sub("", body).strip()
    return re.sub(r"^往(低|高)调", r"调\1", body)


def _linked_request(parts: list[tuple[str, bool]]) -> tuple[str, Any] | None:
    """Resolve a bounded two-clause request using evidence from this turn only."""
    if len(parts) != 2:
        return None
    first, second = (_command(*part) for part in parts)
    if _WINDOW_LEAK.fullmatch(first) and _WINDOW_CLOSE_REFERENCE.fullmatch(second):
        return "set_windows", False
    if _FAN_ADJUSTMENT.fullmatch(first) and (match := _FAN_END.fullmatch(second)):
        value = _number(match["target"])
        if value is not None:
            return "set_fan_speed", value
    return None


def _mentions(name: str, text: str) -> bool:
    if name == "set_climate" and _DOMAINS["set_fan_speed"].search(text) and not re.search(r"目标温度|空调温度|车内温度", text):
        return False
    if name == "set_windows":
        text = text.replace("天窗", "")
    return bool(_DOMAINS[name].search(text))


def preference_text(text: str) -> bool:
    """Identify messages that can contain a stable preference."""
    text = unicodedata.normalize("NFKC", text).strip()
    return bool(_PREFERENCE.search(text) and _PREFERENCE_STATEMENT.match(text))


def temperature_reply(text: str) -> float | None:
    """Read a standalone temperature supplied in a clarification turn."""
    command = unicodedata.normalize("NFKC", text).strip().rstrip("。! ")
    match = _TEMP_VALUE.fullmatch(command)
    target = _number(match["target"]) if match else None
    return target if target is not None and 16 <= target <= 32 else None


def _uses_saved_temperature(command: str) -> bool:
    return bool(
        _SET_TO_SAVED_TEMP.fullmatch(command)
        or (_PREFERENCE_REFERENCE.search(command) and _TEMP_PREFERRED.fullmatch(command))
    )


def current_and_default_temperature(text: str) -> tuple[float, int] | None:
    """Recognize an exact compound request with separate current and saved targets."""
    match = _CURRENT_AND_DEFAULT.fullmatch(unicodedata.normalize("NFKC", text).strip())
    if match is None:
        return None
    current, preferred = (_number(match[name]) for name in ("current", "preferred"))
    if current is None or preferred is None or not (16 <= current <= 32 and 16 <= preferred <= 32):
        return None
    return (current, int(preferred)) if preferred.is_integer() else None


def needs_temperature_target(text: str, preference: float | None) -> bool:
    parts = list(_clauses(text))
    if preference is not None or len(parts) != 1:
        return False
    command = _command(*parts[0])
    return bool(_TEMP_TOPIC.fullmatch(command) or _uses_saved_temperature(command))


def _target_from_clause(
    name: str, command: str, *, implied: bool, reference: Any, preference: Any,
) -> tuple[Any, bool] | None:
    if name in ("set_climate", "set_fan_speed"):
        is_climate = name == "set_climate"
        target_pattern = _TEMP_TARGET if is_climate else _FAN_TARGET
        match = target_pattern.fullmatch(command)
        if match is None and implied and is_climate:
            match = _ELLIPTICAL_TARGET.fullmatch(command)
        if match:
            value = _number(match["target"])
            return (value, False) if value is not None else None

        relative = (_TEMP_RELATIVE if is_climate else _FAN_RELATIVE).fullmatch(command)
        if relative and (_mentions(name, command) or implied) and type(reference) in (float, int):
            delta_text = relative["delta"]
            if delta_text is None:
                return None
            delta = 1.0 if delta_text in ("一点", "一些", "些") else _number(delta_text)
            if delta is None or delta <= 0:
                return None
            direction = 1 if relative["direction"] in ("高", "大", "多", "升", "增加", "加") else -1
            return round(reference + direction * delta, 6), True

        if is_climate and preference is not None and (
            _TEMP_TOPIC.fullmatch(command) or _uses_saved_temperature(command)
        ):
            return preference, False
        if not is_climate and preference is not None and (
            _PREFERENCE_REFERENCE.search(command) and _FAN_PREFERRED.fullmatch(command)
        ):
            return preference, False
        return None

    if name == "set_air_circulation":
        if preference is not None and (
            _PREFERENCE_REFERENCE.search(command) and _CIRCULATION_PREFERRED.fullmatch(command)
        ):
            return preference, False
        match = _CIRCULATION_TARGET.fullmatch(command)
        if match:
            return ("inner" if match["target"] == "内循环" else "outer"), False
        return None

    if name == "set_windows" and _CLOSE_WINDOW_VARIANT.fullmatch(command):
        return False, False
    patterns = _WINDOW_PATTERNS if name == "set_windows" else _DEFROST_PATTERNS
    for direction, pattern in patterns.items():
        if pattern.fullmatch(command):
            return direction, False
    return None


def matches_target(name: str, args: Mapping[str, Any], target: Any) -> bool:
    """Check an exact, typed actuator target before LangChain can coerce inputs."""
    arg, _ = ACTUATORS[name]
    if set(args) != {arg}:
        return False
    value = args[arg]
    if name == "set_climate":
        return (
            type(value) in (int, float) and type(target) in (int, float)
            and 16 <= value <= 32 and 16 <= target <= 32
            and math.isclose(value, target, abs_tol=1e-6, rel_tol=0)
        )
    if name == "set_fan_speed":
        return type(value) is int and 0 <= value <= 5 and value == target
    if name == "set_air_circulation":
        return type(value) is str and value in ("inner", "outer") and value == target
    return type(value) is bool and value is target


def authorize_tool_call(
    call: Mapping[str, Any],
    user_texts: Sequence[str],
    *,
    vehicle_state: Mapping[str, Any] | None = None,
    reference_state: Mapping[str, Any] | None = None,
    temperature_preference: float | None = None,
    hvac_preferences: Mapping[str, Any] | None = None,
    focus_tool: str | None = None,
    allow_history_inference: bool = True,
) -> Authorization:
    """Check a supported clause against the exact arguments to be executed."""
    name = call.get("name")
    args = call.get("args")
    if not isinstance(name, str) or not isinstance(args, Mapping):
        return Authorization(False, "MALFORMED_CALL")
    if not user_texts or not isinstance(user_texts[-1], str) or not user_texts[-1].strip():
        return Authorization(False, "NO_USER_REQUEST")
    if name in READ_TOOLS:
        return Authorization(not args, "READ_ONLY" if not args else "UNEXPECTED_ARGUMENTS")
    if name not in ACTUATORS:
        return Authorization(False, "UNREGISTERED_TOOL_DENIED")

    target, reason, relative_reference = _requested_target(
        name, user_texts, vehicle_state, reference_state, temperature_preference, hvac_preferences,
        focus_tool, allow_history_inference,
    )
    if target is None:
        return Authorization(False, reason)
    allowed = matches_target(name, args, target)
    return Authorization(allowed, reason if allowed else "TARGET_NOT_REQUESTED",
                         relative_reference if allowed else None)


def _looks_like_cabin_command(body: str, questioned: bool) -> bool:
    return bool((_DIRECT_ACTION_HINT.search(_command(body, questioned))
                 or (not questioned and _DIRECT_ACTION_HINT.search(body)))
                and any(_mentions(tool, body) for tool in ACTUATORS))


def actuator_clarification(
    name: str, args: Mapping[str, Any], text: str,
) -> tuple[str | None, str] | None:
    """Offer a question when a single-device imperative was only partially parsed."""
    parts = list(_clauses(text))
    if len(parts) != 1:
        return None
    body, questioned = parts[0]
    if (questioned or _NEGATIVE.search(body) or _CONDITIONAL.match(body) or _META.match(body)
            or _PREFERENCE_STATEMENT.match(body) or _AMBIGUOUS_ACTION.search(text)
            or not _looks_like_cabin_command(body, questioned)
            or {tool for tool in ACTUATORS if _mentions(tool, body)} != {name}):
        return None
    if not matches_target(name, args, args.get(ACTUATORS[name][0])):
        return None

    if name in {"set_climate", "set_fan_speed"}:
        climate = name == "set_climate"
        unit = _DEGREE if climate else "[档挡]"
        command = _command(body, questioned)
        amounts = re.findall(rf"(?<![\d{_DIGITS}十]){_NUM}(?![些下点\d{_DIGITS}十])", command)
        # The proposed value must appear as the only original number and have
        # the correct unit. A guessed target cannot become a pending action.
        if len(amounts) == 1 and re.search(rf"{re.escape(amounts[0])}\s*{unit}", command):
            value = _number(amounts[0])
            if value is not None and value == args[ACTUATORS[name][0]]:
                action = f"把空调设到 {value:g}℃" if climate else f"把风量设到 {value:g} 档"
                return "confirm_action", f"你是要{action}吗？请确认。"
        if amounts:
            return None
        return (("temperature_target", "你希望把空调设到多少度？")
                if climate else (None, "你希望把风量设到几档？"))
    return None, {
        "set_windows": "你是想打开车窗还是关闭车窗？",
        "set_front_defrost": "你是想开启还是关闭前挡风除雾？",
        "set_air_circulation": "你是想切换到内循环还是外循环？",
    }[name]


def can_suggest_comfort(
    text: str, vehicle_state: Mapping[str, Any], preferences: Mapping[str, Any],
) -> bool:
    """Screen for statements eligible for a read-only comfort proposal."""
    parts = list(_clauses(text))
    if not parts or any(
        questioned or body.endswith(("吗", "么")) or _CONDITIONAL.match(body) or _META.match(body)
        or _NEGATIVE.search(body) or _QUESTION.search(body)
        or _PREFERENCE_STATEMENT.match(body)
        for body, questioned in parts
    ):
        return False
    return not any(_looks_like_cabin_command(*part) for part in parts) and not requested_actions(
        [text], vehicle_state, preferences,
    )


def is_standalone_window_open_request(text: str) -> bool:
    """Check a single explicit request with the same rules as the tool guard."""
    if sum(1 for _ in _clauses(text)) != 1:
        return False
    call = {"name": "set_windows", "args": {"is_open": True}}
    return authorize_tool_call(call, [text]).allowed


def window_command_after_state_comment(text: str) -> bool | None:
    """Accept a separate explicit window command; never use the spoken speed."""
    parts = list(_clauses(text))
    if len(parts) != 2 or parts[0][1] or not _WINDOW_STATE_COMMENT.fullmatch(parts[0][0]):
        return None
    command = _command(*parts[1])
    target = _target_from_clause("set_windows", command, implied=False, reference=None, preference=None)
    return target[0] if target else None


def needs_relative_device(text: str, focus_tool: str | None) -> bool:
    parts = list(_clauses(text))
    if len(parts) != 1 or any(_mentions(tool, parts[0][0]) for tool in ACTUATORS):
        return False
    command = _command(*parts[0])
    # Require an adjustment cue so plain comments such as "高一些" do not
    # silently change how ordinary conversation is routed.
    if not re.match(r"^(?:再|接着|继续|往上|往下|稍微|调整|调高|调低)", parts[0][0]):
        return False
    candidates = {
        name for name, pattern in (("set_climate", _TEMP_RELATIVE), ("set_fan_speed", _FAN_RELATIVE))
        if (match := pattern.fullmatch(command)) and match["delta"]
    }
    return bool(candidates) and focus_tool not in candidates


def has_same_device_conflict(text: str) -> bool:
    """Flag a positive exact action with a restriction on the same device."""
    parts = list(_clauses(text))
    for name in ACTUATORS:
        restricted = any(_mentions(name, body) and _NEGATIVE.search(body)
                         and not _KEEP_MEMORY_ONLY.fullmatch(body) for body, _ in parts)
        if restricted and any(
            not _NEGATIVE.search(body) and _target_from_clause(
                name, _command(body, questioned), implied=False, reference=None, preference=None,
            ) is not None
            for body, questioned in parts
        ):
            return True
    return False


def _requested_target(
    name: str, user_texts: Sequence[str],
    vehicle_state: Mapping[str, Any] | None,
    reference_state: Mapping[str, Any] | None,
    temperature_preference: float | None,
    hvac_preferences: Mapping[str, Any] | None,
    focus_tool: str | None = None,
    allow_history_inference: bool = True,
) -> tuple[Any, str, tuple[str, float] | None]:
    compound = current_and_default_temperature(user_texts[-1]) if name == "set_climate" else None
    if compound is not None:
        return compound[0], "EXPLICIT_TARGET_MATCH", None
    parts = list(_clauses(user_texts[-1]))
    if any(_CONDITIONAL.match(body) or _META.match(body) for body, _ in parts):
        return None, "CONDITIONAL_OR_INFORMATION_REQUEST", None
    if any(_CANCEL_CLAUSE.fullmatch(body) for body, _ in parts):
        return None, "NEGATED_DEVICE_REQUEST", None

    if name == "set_windows" and any("天窗" in body and not _NEGATIVE.search(body) for body, _ in parts):
        return None, "UNSUPPORTED_WINDOW_DEVICE", None

    named = [body for body, _ in parts if _mentions(name, body) and not _KEEP_MEMORY_ONLY.fullmatch(body)]
    if any(_NEGATIVE.search(body) for body in named):
        return None, "NEGATED_DEVICE_REQUEST", None

    previous = user_texts[-2] if len(user_texts) > 1 else ""
    prior_devices = {tool for tool in ACTUATORS if _mentions(tool, previous)}
    implied = (
        not any(_mentions(tool, body) for body, _ in parts for tool in ACTUATORS)
        and ((allow_history_inference and prior_devices == {name}) or focus_tool == name)
    )
    _, field = ACTUATORS[name]
    reference = (reference_state or vehicle_state or {}).get(field)
    preference = temperature_preference if name == "set_climate" else (hvac_preferences or {}).get(field)
    preference_statement = bool(_PREFERENCE_STATEMENT.match(parts[0][0])) if parts else False
    targets = []
    linked = _linked_request(parts)
    if linked is not None and linked[0] == name:
        targets.append((linked[1], False))
    for body, questioned in parts:
        if preference_statement or _NEGATIVE.search(body):
            continue
        command = _command(body, questioned)
        target = _target_from_clause(
            name, command, implied=implied, reference=reference,
            preference=preference,
        )
        if target is not None:
            targets.append(target)

    if not targets:
        return None, "NO_EXPLICIT_TARGET", None
    expected = targets[0][0]
    if any(value != expected for value, _ in targets):
        return None, "CONFLICTING_TARGETS", None
    if any(relative for _, relative in targets):
        observed = (vehicle_state or {}).get(field)
        if observed not in (reference, expected):
            return None, "STALE_RELATIVE_REFERENCE", None
        return expected, "EXPLICIT_TARGET_MATCH", (field, reference)
    return expected, "EXPLICIT_TARGET_MATCH", None



def requested_actions(
    user_texts: Sequence[str], vehicle_state: Mapping[str, Any], preferences: Mapping[str, Any],
    *, focus_tool: str | None = None,
) -> list[tuple[str, Any]]:
    """Build field updates for the offline demo using the same intent rules."""
    actions = []
    for name, (key, field) in ACTUATORS.items():
        target, _, _ = _requested_target(
            name, user_texts, vehicle_state, vehicle_state, preferences.get("temperature_c"), preferences, focus_tool,
        )
        if name == "set_fan_speed" and type(target) in (int, float) and 0 <= target <= 5 and target == int(target):
            target = int(target)
        if target is not None and matches_target(name, {key: target}, target):
            actions.append((field, target))
    return actions


def standalone_actions(
    text: str, vehicle_state: Mapping[str, Any], preferences: Mapping[str, Any],
    *, focus_tool: str | None = None,
) -> list[tuple[str, Any]]:
    """Use the shared authorizer grammar only when one whole clause is understood."""
    normalized = unicodedata.normalize("NFKC", text).strip().rstrip("。!")
    normalized = re.sub(r"^好(?:的)?[,，]\s*(?=那|先|请|帮我|再)", "", normalized)
    if not normalized or normalized[0] in _OUTER_QUOTES:
        return []
    clauses = list(_clauses(normalized))
    if len(clauses) == 2 and not clauses[-1][1] and _POLITE_END.fullmatch(clauses[-1][0]):
        clauses.pop()
    # A separately stated instruction to keep the stored preference is
    # compatible with an explicit one-off temperature change.
    if len(clauses) == 2 and _KEEP_MEMORY_ONLY.fullmatch(clauses[1][0]):
        if not re.match(r"^(?:仅这一次|这一次|这次|本次)", clauses[0][0]):
            return []
    elif len(clauses) != 1 and _linked_request(clauses) is None:
        return []
    return requested_actions([normalized], vehicle_state, preferences, focus_tool=focus_tool)


def cabin_values(text: str) -> dict[str, int | str]:
    """Extract unambiguous unit-bearing preference values from user text."""
    text = unicodedata.normalize("NFKC", text)
    values: dict[str, int | str] = {}
    for key, name, unit, minimum, maximum in (
        ("temperature_c", "set_climate", _DEGREE, 16, 32),
        ("fan_speed", "set_fan_speed", r"(?:档|挡)", 0, 5),
    ):
        targets = {
            _number(match.group(1))
            for match in re.finditer(rf"({_NUM})\s*{unit}", text)
        }
        names_device = any(_mentions(name, body) for body, _ in _clauses(text))
        temperature_shorthand = name == "set_climate" and bool(re.search(
            rf"(?:喜欢|默认|偏好)\s*(?:是|为)?\s*{_NUM}\s*{_DEGREE}", text,
        ))
        if len(targets) == 1 and (names_device or temperature_shorthand):
            value = next(iter(targets))
            if value is not None and minimum <= value <= maximum and value.is_integer():
                values[key] = int(value)
    modes = set(re.findall(_CIRCULATION, text))
    if len(modes) == 1:
        values["circulation_mode"] = "inner" if "内循环" in modes else "outer"
    return values
