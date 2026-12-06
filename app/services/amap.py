"""Gaode Web Service POI search, driving routes, and static route previews."""
from __future__ import annotations

import math
import os
from urllib.parse import urlencode

from app.services.amap_uri import map_provider
from app.services.contracts import PlacesInput, RouteInput
from app.services.providers import ProviderError, fetch, fetch_json
from app.services.travel import _distance, _point, choose_place

API = "https://restapi.amap.com"
SITE = "https://www.amap.com/"
COORDINATE_SYSTEM = "gcj02"
_POINT_LIMIT = 48
_CATEGORIES = {
    "charging_station": "011100", "parking": "150900", "cafe": "050500",
    "restaurant": "050000", "fuel": "010100",
}


def enabled() -> bool:
    return map_provider() == "amap_web"


def _key() -> str:
    key = os.getenv("CABINPILOT_AMAP_KEY", "").strip()
    if not key:
        raise ProviderError("请在 .env 配置高德 Web 服务 Key（CABINPILOT_AMAP_KEY）并重启")
    return key


def _request(endpoint: str, params: dict, *, ttl: int):
    body, fetched_at = fetch_json(f"{API}{endpoint}", {**params, "key": _key()}, ttl=ttl)
    if str(body.get("status")) != "1":
        code = str(body.get("infocode", ""))
        suffix = f"（错误码 {code}）" if code.isascii() and code.isdecimal() and len(code) == 5 else ""
        raise ProviderError(f"高德请求失败，请检查接口权限、Key 或额度{suffix}")
    return body, fetched_at


def _coordinates(value: str) -> tuple[float, float]:
    lon, lat = value.split(",")
    return _point(float(lon), float(lat))


def _location(place: dict) -> str:
    lon, lat = _point(place["lon"], place["lat"])
    return f"{lon:.6f},{lat:.6f}"


def _text(value, limit: int) -> str:
    # AMap uses an empty array for some missing POI fields.
    return value.strip()[:limit] if isinstance(value, str) else ""


def _places(query: str | None, limit: int, *, center: dict | None = None,
            category: str | None = None) -> list[dict]:
    params: dict = {"offset": limit, "extensions": "base"}
    if query:
        params["keywords"] = query
    if center is not None:
        params.update(location=_location(center), radius=4000, sortrule="distance")
    if category:
        params["types"] = _CATEGORIES[category]
    endpoint = "/v3/place/text" if center is None else "/v3/place/around"
    body, _ = _request(endpoint, params, ttl=600 if center else 1800)
    rows = body.get("pois", [])
    if not isinstance(rows, list):
        raise ProviderError("高德地点结果格式异常")
    places = []
    for row in rows[:limit]:
        if not isinstance(row, dict):
            continue
        name = _text(row.get("name"), 160)
        try:
            lon, lat = _coordinates(_text(row.get("location"), 64))
        except ValueError:
            continue
        if not name:
            continue
        city = _text(row.get("cityname"), 80)
        address = " · ".join(dict.fromkeys(filter(None, (
            _text(row.get("pname"), 50), city, _text(row.get("adname"), 50), _text(row.get("address"), 150),
        ))))[:260]
        url = "https://uri.amap.com/marker?" + urlencode({
            "position": f"{lon:.6f},{lat:.6f}", "name": name,
            "coordinate": "gaode", "callnative": 0, "src": "CabinPilot",
        })
        place = {"name": name, "address": address, "lon": lon, "lat": lat, "url": url,
                 "city": city, "coordinate_system": COORDINATE_SYSTEM}
        if center is not None:
            place["distance_m"] = _distance(center, place)
        places.append(place)
    return places


def _resolve(query: str, field: str, choice: int | None = None) -> dict:
    return choose_place(query, _places(query, 5), field, choice)


def search_places(args: PlacesInput) -> tuple[str, dict]:
    center = _resolve(args.near, "near", args.near_choice) if args.near else None
    places = _places(args.query, args.limit, center=center, category=args.category)
    if center is not None:
        places = sorted((place for place in places if place["distance_m"] <= 4000),
                        key=lambda place: place["distance_m"])
    message = f"找到 {len(places)} 个地点。" if places else "没有找到匹配的地点。"
    return message, {"places": places, "near": center, "category": args.category}


def plan_route(args: RouteInput, *, selected_destination: dict | None = None) -> tuple[str, dict]:
    origin = _resolve(args.origin, "origin", args.origin_choice)
    destination = selected_destination or _resolve(args.destination, "destination", args.destination_choice)
    waypoints = [_resolve(value, "waypoint") for value in args.waypoints]
    if all(_distance(origin, stop) < 5 for stop in [*waypoints, destination]):
        raise ProviderError("起点与终点过近")
    params = {"origin": _location(origin), "destination": _location(destination), "show_fields": "cost,polyline"}
    if waypoints:
        params["waypoints"] = ";".join(_location(place) for place in waypoints)
    body, fetched_at = _request("/v5/direction/driving", params, ttl=180)
    paths = body.get("route", {}).get("paths")
    if not paths:
        raise ProviderError("高德没有返回可达路径")
    path = paths[0]
    distance = float(path["distance"])
    duration = float(path["cost"]["duration"])
    if not (math.isfinite(distance) and math.isfinite(duration) and distance >= 0 and duration >= 0):
        raise ProviderError("高德距离或耗时数据异常")
    points = []
    for step in path.get("steps", []):
        for raw in step.get("polyline", "").split(";"):
            if raw:
                point = _coordinates(raw)
                if not points or point != points[-1]:
                    points.append(point)
    if len(points) < 2:
        raise ProviderError("高德路线缺少轨迹")
    if len(points) > 1500:
        points = [points[index * (len(points) - 1) // 1499] for index in range(1500)]
    link_params = {"from": params["origin"], "to": params["destination"],
                   "mode": "car", "src": "CabinPilot", "callnative": "0"}
    if len(waypoints) == 1:
        link_params["via"] = _location(waypoints[0])
    data = {
        "origin": origin, "destination": destination, "waypoints": waypoints,
        "distance_m": round(distance), "duration_s": round(duration),
        "coordinates": [list(point) for point in points], "coordinate_system": COORDINATE_SYSTEM,
        "map_url": "https://uri.amap.com/navigation?" + urlencode(link_params),
        "fetched_at": fetched_at.isoformat(),
    }
    return f"从{origin['name']}到{destination['name']}预计 {distance / 1000:.1f} 公里，约 {max(1, round(duration / 60))} 分钟。", data


def route_preview(path: str) -> tuple[bytes, str]:
    points = path.split(";")
    if not 2 <= len(points) <= _POINT_LIMIT:
        raise ValueError("路线预览需要 2 至 48 个轨迹点")
    locations = [f"{lon:.6f},{lat:.6f}" for lon, lat in map(_coordinates, points)]
    params = {
        "key": _key(), "size": "800*375",
        "markers": f"mid,0x235943,A:{locations[0]}|mid,0xC75038,B:{locations[-1]}",
        "paths": "5,0x235943,1,,:" + ";".join(locations),
    }
    image, _ = fetch(f"{API}/v3/staticmap", params, ttl=600)
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        return image, "image/png"
    if image.startswith(b"\xff\xd8\xff"):
        return image, "image/jpeg"
    raise ProviderError("高德静态地图不可用，请检查接口权限或额度")
