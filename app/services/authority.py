"""Keep outbound query terms scoped to a user request or its verified follow-up."""
from __future__ import annotations

import re
import unicodedata

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.services.contracts import SERVICE_INPUTS
from app.services.intent import choice_number, service_candidates

_CUES = {
    "plan_route": r"导航|路线|怎么去|怎么走|开车|驾车|从.+(?:到|去|前往)|去往|出发",
    "search_places": r"地点|附近|地址|在哪|找.{0,25}(?:站|店|场|馆|路|餐厅)|地图|充电站|停车场|咖啡店|加油站|餐厅|导航(?:去|到|前往)|开车去|打开高德搜索",
    "get_weather": r"天气|天气预报|气温|降雨|下雨|下雪|降温|刮风",
    "get_news": r"新闻|头条|资讯|时事|最新消息",
    "search_web": r"网页|网站|上网|网上|搜索|检索|搜一下|查一下|查资料|查找",
}
_FIELDS = {
    "plan_route": ("origin", "destination", "waypoints"),
    "search_places": ("query", "near"),
    "get_weather": ("location",),
    "get_news": ("topic",),
    "search_web": ("query",),
}
_PLACE_REFERENCE = re.compile(
    r"(?:那就|就)?(?:选择|选|用|要)?(?:刚才提到的|刚刚提到的)?(?P<label>[^，,。；;！？!?\n]{2,60}?)"
    r"(?:的?(?:那个|那一个))?(?:吧)?[。！!\s]*"
)
_CHOICE_FIELDS = {"origin", "destination", "near", "location"}
_NEGATIVE = re.compile(r"(?:别|不要|不用|无需|不必|不想|停止).{0,10}(?:查|搜|检索|导航|路线|联网)")
_INDIRECT = re.compile(r"^(?:请)?(?:如果|假如|假设|除非|举例|解释|演示|翻译|转述|复述|引用|[“「『\"'])")
_SPLIT = re.compile(r"[，,。；;！？!?\n]|并且|然后|同时|顺便|再查")
_CATEGORY_CUES = {
    "charging_station": r"充电(?:站|桩|点)?|快充",
    "parking": r"停车|车位",
    "cafe": r"咖啡",
    "restaurant": r"餐厅|餐馆|饭店|吃饭|美食",
    "fuel": r"加油|油站",
}


def _normalize(value: str) -> str:
    return re.sub(r"[\s·、，,。]+", "", unicodedata.normalize("NFKC", value)).casefold()


def _user_messages(messages) -> list[int]:
    return [i for i, m in enumerate(messages) if isinstance(m, HumanMessage) and isinstance(m.content, str)]


def _candidate_labels(candidate: dict) -> set[str]:
    name = _normalize(str(candidate.get("name") or ""))
    city = _normalize(str(candidate.get("city") or ""))
    short_city = city.removesuffix("市")
    return {name, city, short_city, city + name, short_city + name} - {""}


def resume_service_choice(messages) -> dict | None:
    users = _user_messages(messages)
    if len(users) < 2:
        return None

    latest = messages[users[-1]].content.strip()
    ordinal = choice_number(latest)
    reference = _PLACE_REFERENCE.fullmatch(latest) if ordinal is None else None
    if ordinal is None and reference is None:
        return None

    if ordinal is not None:
        wanted_choice = ordinal
        wanted_label = ""
    else:
        wanted_choice = None
        wanted_label = _normalize(reference["label"])

    calls = {}
    matches = []
    for message in messages[users[-2] + 1 : users[-1]]:
        if isinstance(message, AIMessage):
            calls.update({call["id"]: call for call in message.tool_calls})
            continue
        if not isinstance(message, ToolMessage) or not isinstance(message.artifact, dict):
            continue

        call = calls.get(message.tool_call_id)
        result = message.artifact
        if not call or call["name"] not in SERVICE_INPUTS or result.get("status") != "clarify":
            continue

        data = result.get("data") or {}
        field = data.get("field")
        if field not in _CHOICE_FIELDS:
            continue

        for choice, candidate in enumerate(data.get("candidates") or [], start=1):
            by_label = wanted_choice is None and wanted_label in _candidate_labels(candidate)
            if wanted_choice == choice or by_label:
                matches.append({
                    "name": call["name"],
                    "args": {**call["args"], f"{field}_choice": choice},
                })

    return matches[0] if len(matches) == 1 else None


def service_authorized(name: str, args: dict, messages) -> bool:
    users = _user_messages(messages)
    if not users:
        return False
    if any(key.endswith("_choice") and value is not None for key, value in args.items()):
        matched = resume_service_choice(messages)
        if not matched or matched["name"] != name:
            return False
        from pydantic import ValidationError

        try:
            return SERVICE_INPUTS[name].model_validate(matched["args"]) == SERVICE_INPUTS[name].model_validate(args)
        except ValidationError:
            return False
    latest = messages[users[-1]].content
    if any(_NEGATIVE.search(part) or _INDIRECT.match(part.strip()) for part in _SPLIT.split(latest)):
        return False
    if name == "get_weather":
        expected = SERVICE_INPUTS[name].model_validate(args)
        direct = [action for action in service_candidates(latest) if action["name"] == name]
        if direct:
            return any(SERVICE_INPUTS[name].model_validate(action["args"]) == expected for action in direct)
    latest_normalized = _normalize(latest)
    terms = [_normalize(str(value)) for key in _FIELDS[name]
             for value in ((args.get(key) or []) if key == "waypoints" else [args.get(key)]) if value]
    if name == "search_places" and args.get("category"):
        cue = _CATEGORY_CUES.get(args["category"])
        if not cue or not re.search(cue, latest):
            return False
    if name == "plan_route":
        from_to = re.search(r"从([^，,。；;！？!?]+?)(?:出发)?(?:去往|前往|到|去)", latest)
        if from_to and _normalize(args.get("origin", "")) not in _normalize(from_to[1]):
            return False
    cue = re.search(_CUES[name], latest)
    if name == "get_weather" and not cue and terms:
        location = re.escape(terms[0])
        cue = re.search(
            rf"{location}(?:现在|今天|目前)?有?(?:多少|几)度[啊呀呢]?(?:[?!？！]|$)",
            latest_normalized,
        )

    if cue and all(term in latest_normalized for term in terms):
        return True
    if len(users) < 2 or not terms:
        return False
    previous = messages[users[-2]].content
    if _NEGATIVE.search(previous) or not re.search(_CUES[name], previous):
        return False
    # A short follow-up can add a missing location. Old terms only come from
    # the immediately preceding user query, never from model/tool text.
    if len(latest) > 100 or len([part for part in _SPLIT.split(latest) if part.strip()]) > 1:
        return False
    previous_normalized = _normalize(previous)
    return (any(term in latest_normalized and term not in previous_normalized for term in terms)
            and all(term in latest_normalized or term in previous_normalized for term in terms))
