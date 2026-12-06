"""Typed model suggestions for preferences the user may choose to save."""
from __future__ import annotations

import re
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.safety.authorization import cabin_values

PREFERENCE_HINT = "suggest_cabin_preference"
PREFERENCE_PROMPT = """
用户表达稳定的座舱喜好时，可使用 suggest_cabin_preference 并引用本轮原话。只填写用户给出的参数。
后端询问是否保存。临时设置、假设、转述、否定或明确不保存时无需提出。每次只提交一个偏好建议，
不要与执行工具一起调用。存在明确的当前操作时，优先处理当前操作。
"""
_STABLE = re.compile(r"平时|平常|常用|习惯|一直|(?:我|对我).{0,30}(?:喜欢|舒服|偏好)")
_EXCLUDE = re.compile(
    r"今天|本次|这次|暂时|临时|如果|假如|假设|可能|他(?:说|喜欢)|她(?:说|喜欢)|"
    r"举例|解释|翻译|不喜欢|不舒服|不想|不再|以前|(?:别|不要|不用|不必|无需|不需要).{0,12}(?:记|存)|[?？]"
)


class PreferenceHint(BaseModel):
    """Suggest an HVAC preference that the current user may confirm."""

    name: ClassVar[str] = PREFERENCE_HINT
    model_config = ConfigDict(title=PREFERENCE_HINT, extra="forbid", strict=True)
    evidence: str = Field(min_length=2, max_length=400, description="本轮用户的原文")
    temperature_c: int | None = Field(default=None, ge=16, le=32)
    fan_speed: int | None = Field(default=None, ge=0, le=5)
    circulation_mode: Literal["inner", "outer"] | None = None


def can_offer_preference(text: str) -> bool:
    return bool(_STABLE.search(text) and not _EXCLUDE.search(text) and cabin_values(text))


def parse_preference_hint(args: dict, text: str) -> tuple[dict, str] | None:
    try:
        hint = PreferenceHint.model_validate(args)
    except ValidationError:
        return None
    evidence = hint.evidence.strip()
    changes = hint.model_dump(exclude={"evidence"}, exclude_none=True)
    supported = cabin_values(evidence)
    if (
        not can_offer_preference(text) or len(evidence) < 2 or evidence not in text or not changes
        or any(supported.get(key) != value for key, value in changes.items())
    ):
        return None
    return changes, evidence
