"""Shared service execution for API forms and agent tools."""
from __future__ import annotations

import os

from app.services import amap, amap_uri, information, travel
from app.services.contracts import RouteInput, ServiceName, ServiceInput
from app.services.providers import ProviderError, ProviderRequestError

SERVICES = {
    "plan_route": ("路线规划", "OSRM · OpenStreetMap", travel.OSM, travel.plan_route),
    "search_places": ("地点搜索", "OpenStreetMap", travel.OSM, travel.search_places),
    "get_weather": ("天气", "Open-Meteo", information.OPEN_METEO, information.get_weather),
    "get_news": ("新闻", "ZAKER 新闻", information.ZAKER_NEWS, information.get_news),
    "search_web": ("网页搜索", "Bing", information.BING, information.search_web),
}

AMAP_SERVICES = {
    "plan_route": ("路线规划", "高德地图", amap.SITE, amap.plan_route),
    "search_places": ("地点搜索", "高德地图", amap.SITE, amap.search_places),
}

AMAP_URI_SERVICES = {"plan_route": amap_uri.plan_route, "search_places": amap_uri.search_places}

FIELD_LABELS = {"origin": "出发地", "destination": "目的地", "near": "附近地点", "location": "天气地点", "waypoint": "途经点"}


def execute_service(name: ServiceName, args: ServiceInput, *, selected_destination: dict | None = None) -> dict:
    map_provider = amap_uri.map_provider()
    if name in AMAP_URI_SERVICES and map_provider == "amap_uri":
        label = "高德路线入口" if name == "plan_route" else "高德地点搜索"
        message, data = AMAP_URI_SERVICES[name](args)
        return {"kind": name, "label": label, "source": {"name": "高德地图", "url": amap_uri.SITE},
                "success": True, "status": "handoff", "message": message, "data": data}
    use_amap = name in AMAP_SERVICES and map_provider == "amap_web"
    if use_amap:
        label, provider, url, execute = AMAP_SERVICES[name]
    elif name == "get_news" and os.getenv("CABINPILOT_NEWS_PROVIDER", "").strip().lower() == "google":
        label, provider, url, execute = "新闻", "Google News", information.GOOGLE_NEWS, information.get_google_news
    else:
        label, provider, url, execute = SERVICES[name]
    result = {"kind": name, "label": label, "source": {"name": provider, "url": url}}
    try:
        if name == "plan_route" and selected_destination is not None:
            is_amap_place = selected_destination.get("coordinate_system") == amap.COORDINATE_SYSTEM
            if is_amap_place != use_amap:
                raise ProviderError("地图数据源已切换，请重新搜索并选择目的地")
            message, data = execute(args, selected_destination=selected_destination)
        else:
            message, data = execute(args)
    except travel.PlaceChoice as exc:
        field = FIELD_LABELS[exc.field]
        message = f"“{exc.query}”有多个匹配地点，请确认{field}。" if exc.places else f"找不到“{exc.query}”，请提供更完整的{field}。"
        candidates = [dict(place, choice=i) for i, place in enumerate(exc.places, 1)]
        return {**result, "success": False, "status": "clarify", "message": message,
                "data": {"field": exc.field, "query": exc.query, "candidates": candidates}}
    except ProviderError as exc:
        data = {}
        if (isinstance(exc, ProviderRequestError) and name == "plan_route"
                and map_provider == "osm" and isinstance(args, RouteInput)):
            hint, fallback = amap_uri.plan_route(args)
            data = {
                "map_url": fallback["map_url"],
                "fallback_hint": hint,
                "show_route_example": (
                    args.origin == "杭州西湖" and args.destination == "杭州东站" and not args.waypoints
                    and args.origin_choice is None and args.destination_choice is None and selected_destination is None
                ),
            }
        return {**result, "success": False, "status": "unavailable", "message": f"{label}暂不可用，{exc}。", "data": data}
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        return {**result, "success": False, "status": "unavailable", "message": f"{label}数据暂不可用，请稍后重试。", "data": {}}
    source = data.pop("source_override", result["source"])
    return {**result, "source": source, "success": True, "status": "ok", "message": message, "data": data}
