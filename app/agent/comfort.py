"""An optional model hint that can request a proposal but cannot change state."""

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.safety.confirmation import ComfortNeed

COMFORT_HINT = "suggest_comfort_adjustment"
COMFORT_PROMPT = """
本轮可以使用 suggest_comfort_adjustment。只有驾驶员描述自己或当前座舱的冷、热、闷、挡风玻璃起雾或风力过强，且未指定操作时，才调用此提示函数。
need 只表达舒适需求，evidence 必须逐字引用本轮用户原文。不要同时调用其他工具。后端会生成建议并等待用户确认。
天气、车况查询、转述、假设、记忆和明确的控制请求不使用此函数。根据本轮消息判断问题是否仍然存在，以及用户的否定或保持要求具体限制了哪个动作。已经消失的问题或用户要求保持的设置无需建议调整。
"""


class ComfortHint(BaseModel):
    """Report a cabin comfort need so the server can ask for confirmation."""

    name: ClassVar[str] = COMFORT_HINT
    model_config = ConfigDict(title=COMFORT_HINT, extra="forbid", strict=True)
    need: ComfortNeed = Field(description="cooler 降温、warmer 升温、fresh_air 换气、defog 除雾、less_fan 减小风量")
    evidence: str = Field(min_length=2, max_length=80, description="本轮用户原话中的连续片段")


def parse_comfort_hint(args: dict, text: str) -> ComfortHint | None:
    try:
        hint = ComfortHint.model_validate(args)
    except ValidationError:
        return None
    evidence = hint.evidence.strip()
    return hint if len(evidence) >= 2 and evidence in text else None
