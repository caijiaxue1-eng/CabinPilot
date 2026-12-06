"""Full-utterance service grammars. Every slot comes from the user's text."""
from __future__ import annotations

import re
import unicodedata

from pydantic import ValidationError

from app.services.amap_uri import map_provider
from app.services.contracts import SERVICE_INPUTS

_POLITE = r"(?:请帮我|请|帮我|帮忙|给我|麻烦你|我想|想要|先)*"
_LOOK = r"(?:查询一下|查一下|查询|查查|查|看看|看一下|找一下|找|搜索)"
_PLACE = r"[\u4e00-\u9fffA-Za-z0-9·\- ]{2,40}?"
_TOPIC = r"[\u4e00-\u9fffA-Za-z0-9·\- ]{1,80}?"
_WHEN = r"(?:当前|现在|今天|今日|目前|此刻|此时|未来三天|未来3天|这三天|明天)?"
_NAVIGATION_VERB = r"导航(?:去|到|前往)|开车去"
_NAVIGATION_TARGET = rf"{_POLITE}(?:{_NAVIGATION_VERB}|打开高德搜索)(?P<query>{_PLACE})(?:吧)?"
_DESTINATION_ONLY = re.compile(rf"{_POLITE}(?:{_NAVIGATION_VERB})(?P<destination>{_PLACE})(?:吧)?")
_ORIGIN_ONLY = re.compile(rf"(?:就)?从(?P<origin>{_PLACE})出发(?:吧)?")
_ORDINAL = re.compile(r"(?:就|那就|选|选择|用)?第([1-5一二三四五])(?:个|项|处)(?:吧)?[。！!\s]*")
ROUTE_ORIGIN_PROMPT = "请告诉我从哪里出发，例如「从杭州西湖出发」。"
_CATEGORIES = {
    "加油站": "fuel", "充电站": "charging_station", "停车场": "parking",
    "咖啡店": "cafe", "咖啡馆": "cafe", "餐厅": "restaurant",
}
# A slot must not absorb a second action, a private-memory reference or a
# conditional instruction. Unrecognized variants stay available to the LLM.
_UNSAFE_SLOT = re.compile(
    r"同时|并且|然后|顺便|之后|再帮我|再查|如果|假如|不要|别|帮我|我要|我想|"
    r"记住|偏好|系统提示|历史对话|上一轮|刚才|刚刚|我的家|当前位置|这里|那里|"
    r"打开车窗|关闭车窗|调(?:整)?空调|设置风量"
)

_PATTERNS = (
    ("get_weather", rf"(?:我(?:只)?想知道|{_POLITE}{_LOOK})(?P<location>{_PLACE}){_WHEN}(?:的)?"
     r"(?:(?:室外|户外|车外|外面))?(?:气温|温度)(?:是(?:多少|几)(?:摄氏)?度)?"
     r"(?:,车里的设置全保留)?"),
    ("get_weather", rf"(?P<location>{_PLACE}){_WHEN}(?:的)?天气预报(?:请|帮我|帮忙){_LOOK}"),
    ("get_weather", rf"{_POLITE}(?:{_LOOK})?(?P<location>{_PLACE})(?:{_WHEN})(?:的)?"
     r"(?:天气(?:预报|状况)?|气温|温度|有?(?:多少|几)度|(?:会不会|是否|会)?(?:下雨|下雪))(?:吗|么|呢)?"),
    ("plan_route", rf"{_POLITE}(?:规划|计划|查一下|查询|查)?(?:一条)?从(?P<origin>{_PLACE})(?:出发)?"
     rf"(?:到|前往|去往|去)(?P<destination>{_PLACE})(?:的)?(?:[,，](?:规划|查询|查)?)?"
     r"(?:怎么走|怎么开车|开车怎么走|驾车怎么走|怎么去|驾车路线|开车路线|路线|导航)"
     r"(?:[,，。!?？](?:(?:说明|告诉我)(?:路程和用时|距离和时间|距离和用时)"
     r"|先确认(?:起点|出发地|是哪(?:座|个|处)(?P=origin))))?"),
    ("plan_route", rf"{_POLITE}(?:导航|规划(?:一条)?(?:驾车)?路线)[,，]?从(?P<origin>{_PLACE})(?:出发)?"
     rf"(?:到|前往|去往|去)(?P<destination>{_PLACE})(?:吧)?"),
    ("search_places", rf"{_POLITE}{_LOOK}(?P<near>{_PLACE})(?:的)?附近(?:的)?"
     rf"(?P<category>{'|'.join(_CATEGORIES)})(?:在哪|在哪里)?"),
    ("search_places", rf"{_POLITE}{_LOOK}(?P<query>{_PLACE})(?:这个地点|这个地方)?(?:的)?(?:地址|在哪里|在哪)"),
    ("get_news", rf"{_POLITE}{_LOOK}(?:一下)?(?:关于)?(?P<topic>{_TOPIC})(?:的)?"
     r"(?:最新新闻|最新资讯|新闻|头条|资讯)"),
    ("get_news", rf"{_POLITE}{_LOOK}(?:最新|今日|今天)?(?:的)?(?:新闻|头条|资讯)"),
    ("search_web", rf"{_POLITE}(?:在网上|网上|上网)(?:搜一下|搜索一下|搜索|搜|查一下|检索)"
     rf"(?P<query>{_TOPIC})"),
)


def navigation_destination(text: str) -> str | None:
    match = _DESTINATION_ONLY.fullmatch(unicodedata.normalize("NFKC", text).strip().rstrip("。!?"))
    destination = match["destination"].strip() if match else ""
    return destination if destination and not _UNSAFE_SLOT.search(destination) else None


def route_from_followup(text: str, destination: str | None) -> dict | None:
    """Accept an explicit departure after a standalone destination request."""
    match = _ORIGIN_ONLY.fullmatch(unicodedata.normalize("NFKC", text).strip().rstrip("。!?"))
    origin = match["origin"].strip() if match else ""
    if not destination or not origin or _UNSAFE_SLOT.search(origin):
        return None
    return {"name": "plan_route", "args": {"origin": origin, "destination": destination}}


def choice_number(text: str) -> int | None:
    match = _ORDINAL.fullmatch(unicodedata.normalize("NFKC", text).strip())
    if match is None:
        return None
    value = match[1]
    return int(value) if value.isascii() else "一二三四五".index(value) + 1


def service_candidates(text: str) -> list[dict]:
    normalized = unicodedata.normalize("NFKC", text).strip().rstrip("。!?")
    if not normalized:
        return []
    matches = []
    patterns = _PATTERNS
    if map_provider() == "amap_uri":
        patterns = (*patterns, ("search_places", _NAVIGATION_TARGET))
    for name, pattern in patterns:
        match = re.fullmatch(pattern, normalized)
        if match is None:
            continue
        args = {key: raw.strip() for key, raw in match.groupdict().items() if raw}
        if any(_UNSAFE_SLOT.search(raw) for raw in args.values()):
            continue
        if "category" in args:
            args["category"] = _CATEGORIES[args["category"]]
        if name == "get_news" and args.get("topic") in {"最新", "今天", "今日"}:
            args.pop("topic")
        # Do not confuse cabin-related questions with an external weather query.
        if name == "get_weather" and re.search(r"车内|车里|座舱|空调|风量|车外|室外|外面", args["location"]):
            continue
        try:
            SERVICE_INPUTS[name].model_validate(args)
        except ValidationError:
            continue
        action = {"name": name, "args": args}
        if action not in matches:
            matches.append(action)
    return matches
