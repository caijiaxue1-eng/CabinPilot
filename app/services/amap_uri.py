"""Official AMap web links for routes and place searches without credentials."""
from __future__ import annotations

import os
from urllib.parse import urlencode

from app.services.contracts import PlacesInput, RouteInput
from app.services.travel import CATEGORIES

SITE = "https://www.amap.com/"


def map_provider() -> str:
    configured = os.getenv("CABINPILOT_MAP_PROVIDER", "").strip().lower()
    if configured == "amap":
        return "amap_uri"
    return configured if configured in {"osm", "amap_uri", "amap_web"} else "osm"


def _search_link(keyword: str) -> str:
    return "https://uri.amap.com/search?" + urlencode({
        "keyword": keyword, "src": "CabinPilot", "callnative": 1,
    })


def plan_route(args: RouteInput) -> tuple[str, dict]:
    route = {"origin": args.origin, "destination": args.destination, "waypoints": args.waypoints}
    message = f"请在高德确认目的地「{args.destination}」，并将「{args.origin}」设为出发地。"
    if args.waypoints:
        message += f"按顺序添加途经点「{'、'.join(args.waypoints)}」。"
    return message, {"map_url": _search_link(args.destination), "requested_route": route}


def search_places(args: PlacesInput) -> tuple[str, dict]:
    category = CATEGORIES[args.category] if args.category else None
    keyword = " ".join(dict.fromkeys(term for term in (args.near, args.query, category) if term))
    return f"在高德查看「{keyword}」的搜索结果并选择地点。", {"map_url": _search_link(keyword)}
