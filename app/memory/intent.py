"""Recognize explicit changes to user preferences before invoking a model."""
from __future__ import annotations

import re
import unicodedata

from app.safety.authorization import cabin_values, preference_text

_ALL = {"temperature_c", "fan_speed", "circulation_mode"}
_FORGET = re.compile(
    r"(?:请|帮我|请帮我|麻烦你)?(?:忘掉|忘记|删除|清除|清空)"
    r"(?:(?:我(?:的|(?:已)?保存的|记住的)|已保存的|保存的|所有|全部|长期|默认)\s*)*"
    r"(?P<field>空调温度|空调|温度|风量|风速|风扇[档挡]位|循环模式|循环)?(?:偏好|记忆|设置)"
)
_CLEAR_SCOPE = {
    "空调温度": "temperature_c", "空调": "temperature_c", "温度": "temperature_c",
    "风量": "fan_speed", "风速": "fan_speed", "循环模式": "circulation_mode", "循环": "circulation_mode",
    "风扇档位": "fan_speed", "风扇挡位": "fan_speed",
}
_KEEP = re.compile(r"(?:别|不要|不用|不必|无需|禁止|不想|不需要).{0,12}(?:保存|记住|修改|改变|删除|清除|记忆|偏好|空调|温度|风量|内循环|外循环)")
_MEMORY_QUESTION = re.compile(r"什么|多少|什么是|怎么|如何|是否|是不是|吗|能否|如果|假如|假设")
_UNRELATED = re.compile(r"车外|室外|天气|摄氏以外|不喜欢|不习惯|不希望|不需要|不再|以前(?:我)?习惯")
_ONE_OFF = re.compile(r"^(?:仅这一次|这一次|这次|本次).+(?:长期|偏好|默认).+(?:不变|原样)")

def requested_forget(text: str) -> set[str]:
    match = _FORGET.fullmatch(unicodedata.normalize("NFKC", text).strip().rstrip("。! "))
    if not match:
        return set()
    field = match["field"]
    return {_CLEAR_SCOPE[field]} if field else set(_ALL)


def preference_updates(text: str) -> dict[str, int | str]:
    """Extract exact values from explicit, stable requests."""
    if not preference_text(text):
        return {}
    if (_KEEP.search(text) or _ONE_OFF.search(text) or _MEMORY_QUESTION.search(text)
            or _UNRELATED.search(text) or "?" in text or "？" in text):
        return {}
    return cabin_values(text)


_EXPLICIT_WRITE = re.compile(
    r"记住|记牢|存为|保存|^(?:请|帮我)?(?:从今以后|以后|今后)|^(?:请|帮我)?把.{1,16}(?:偏好|默认)(?:改|调|设|换)"
    r"|^长期偏好(?:把|将).{1,16}(?:设定|设|定)为"
)


def explicit_preference_updates(text: str) -> dict[str, int | str]:
    normalized = unicodedata.normalize("NFKC", text).strip()
    return preference_updates(normalized) if _EXPLICIT_WRITE.search(normalized) else {}
