"""A fixed search → select → route workflow with server-owned destinations."""
from __future__ import annotations

import re
import unicodedata

from app.services.authority import choice_number

_CATEGORIES = {"咖啡店": "cafe", "咖啡馆": "cafe", "餐厅": "restaurant",
               "停车场": "parking", "充电站": "charging_station", "加油站": "fuel"}
_SEARCH_ROUTE = re.compile(
    r"(?:请|帮我|请帮我)?(?:先)?(?:找|查找|搜索|查一下)"
    r"(?P<near>[\w· ]{2,40}?)(?:的)?附近(?:的)?"
    rf"(?P<category>{'|'.join(_CATEGORIES)})\s*[,;]\s*(?:然后|再)?"
    r"从(?P<origin>[\w· ]{2,40}?)(?:出发)?(?:规划(?:一条)?(?:去|到|前往)?|导航(?:去|到)?|开车去)"
    r"我选的(?:那一家|那个|那家|那一处|那个地点)(?:的)?(?:驾车)?(?:路线)?[。!]*"
)


def parse_search_route(text: str) -> tuple[dict, str] | None:
    match = _SEARCH_ROUTE.fullmatch(unicodedata.normalize("NFKC", text).strip())
    if match is None:
        return None
    near = match["near"].strip()
    origin = match["origin"].strip()
    if near and origin:
        return {"near": near, "category": _CATEGORIES[match["category"]]}, origin
    return None


def selected_destination(text: str, places: list[dict]) -> dict | None:
    index = choice_number(text)
    return places[index - 1] if index is not None and index <= len(places) else None
