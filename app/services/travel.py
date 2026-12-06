"""Place search and driving routes backed by OpenStreetMap data."""
from __future__ import annotations

import math
import os
import re
from urllib.parse import urlencode, urlsplit

from app.services.contracts import PlacesInput, RouteInput
from app.services.providers import ProviderError, fetch_json

OSM = "https://www.openstreetmap.org/copyright"
CATEGORIES = {
    "charging_station": "充电站", "parking": "停车场", "cafe": "咖啡店",
    "restaurant": "餐厅", "fuel": "加油站",
}
_PHOTON_CATEGORY_SEARCH = {
    "charging_station": "charging station", "parking": "parking", "cafe": "coffee",
    "restaurant": "restaurant", "fuel": "fuel",
}


class PlaceChoice(Exception):
    def __init__(self, field: str, query: str, places: list[dict]):
        self.field = field
        self.query = query
        self.places = places


def _point(lon, lat) -> tuple[float, float]:
    if type(lon) not in (int, float) or type(lat) not in (int, float):
        raise ValueError("invalid coordinates")
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("invalid coordinates")
    return float(lon), float(lat)


def _photon(query: str, *, limit: int = 5, near: dict | None = None, category: str | None = None) -> list[dict]:
    url = os.getenv("CABINPILOT_PHOTON_URL", "https://photon.komoot.io/api/")
    params = {"q": query, "limit": limit, "lang": "default"}
    if near:
        lon, lat = near["lon"], near["lat"]
        extent = 0.04 / max(math.cos(math.radians(lat)), 0.05)
        bbox = [max(-180, lon-extent), max(-90, lat-0.04), min(180, lon+extent), min(90, lat+0.04)]
        params.update(lon=lon, lat=lat, bbox=",".join(map(str, bbox)))
    if category:
        params["osm_tag"] = f"amenity:{category}"
    body, _ = fetch_json(url, params, ttl=1800)
    places = []
    for feature in body.get("features", [])[:limit]:
        props = feature.get("properties") or {}
        if category and (props.get("osm_key"), props.get("osm_value")) != ("amenity", category):
            continue
        try:
            lon, lat = _point(*(feature.get("geometry") or {}).get("coordinates", [])[:2])
        except (TypeError, ValueError):
            continue
        name = str(props.get("name") or props.get("street") or query)[:160]
        address = " · ".join(dict.fromkeys(str(props[k]) for k in ("country", "state", "city", "district", "street", "housenumber") if props.get(k)))[:260]
        osm_type = {"N": "node", "W": "way", "R": "relation"}.get(props.get("osm_type"))
        osm_id = props.get("osm_id")
        href = f"https://www.openstreetmap.org/{osm_type}/{osm_id}" if osm_type and type(osm_id) is int else f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=16/{lat}/{lon}"
        places.append({"name": name, "address": address, "lon": lon, "lat": lat, "url": href,
                       "city": str(props.get("city") or props.get("state") or ""),
                       "is_station": props.get("osm_key") == "railway" and props.get("osm_value") == "station"})
    return places


def _normalized(text: str) -> str:
    return re.sub(r"[\s·、，,。]+", "", text).casefold()


def choose_place(query: str, places: list[dict], field: str, choice: int | None) -> dict:
    if choice is not None:
        if choice <= len(places):
            return places[choice - 1]
        raise PlaceChoice(field, query, places)
    exact = [p for p in places if _normalized(p["name"]) == _normalized(query)]
    if len(exact) == 1:
        return exact[0]
    if len(places) == 1:
        return places[0]
    raise PlaceChoice(field, query, places)


def _resolve(query: str, field: str, choice: int | None = None) -> dict:
    return choose_place(query, _place_matches(query), field, choice)


def _place_matches(query: str, limit: int = 5) -> list[dict]:
    places = _photon(query, limit=limit)
    # Separate a compact city prefix from the place name only when the
    # geocoder itself supplies matching city metadata for the new results.
    compact = re.fullmatch(r"([\u4e00-\u9fff]{2})([\u4e00-\u9fff]{2,18})", query)
    if compact:
        city, name = compact.groups()
        if not any(_normalized(p["city"]).startswith(city) for p in places):
            for alternative in (f"{city} {name}", name):
                try:
                    alternatives = _photon(alternative, limit=limit)
                except ProviderError:
                    continue
                scoped = [p for p in alternatives if _normalized(p["city"]).startswith(city)]
                if scoped:
                    places = [p for p in scoped if _normalized(p["name"]) == _normalized(name)] or scoped
                    break
    if query.endswith("站"):
        stations = [p for p in places if p["is_station"] and
                    _normalized(p["name"]).removesuffix("站") == _normalized(query).removesuffix("站")]
        if stations and all(_distance(stations[0], p) < 700 for p in stations):
            return stations[:1]
    return places


def _distance(a: dict, b: dict) -> int:
    phi1, phi2 = math.radians(a["lat"]), math.radians(b["lat"])
    theta = math.radians(b["lon"] - a["lon"])
    h = math.sin((phi2 - phi1) / 2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(theta / 2)**2
    return round(12_742_000 * math.asin(math.sqrt(min(1, h))))


def _nearby(center: dict, category: str, query: str | None) -> list[dict]:
    url = os.getenv("CABINPILOT_OVERPASS_URL", "https://overpass-api.de/api/interpreter")
    expression = f'[out:json][timeout:6];nwr["amenity"="{category}"](around:4000,{center["lat"]},{center["lon"]});out center 60;'
    try:
        body, _ = fetch_json(url, {"data": expression}, ttl=600)
    except ProviderError:
        return _photon(query or _PHOTON_CATEGORY_SEARCH[category], near=center, category=category)
    places = []
    for item in body.get("elements", []):
        coords = item.get("center", item)
        try:
            lon, lat = _point(coords.get("lon"), coords.get("lat"))
        except ValueError:
            continue
        tags = item.get("tags") or {}
        name = str(tags.get("name") or tags.get("operator") or CATEGORIES[category])[:160]
        if query and _normalized(query) not in _normalized(name):
            continue
        kind, osm_id = item.get("type"), item.get("id")
        if kind not in {"node", "way", "relation"} or type(osm_id) is not int:
            continue
        address = " ".join(str(tags[k]) for k in ("addr:city", "addr:street", "addr:housenumber") if tags.get(k))[:260]
        places.append({"name": name, "address": address, "lat": lat, "lon": lon,
                       "url": f"https://www.openstreetmap.org/{kind}/{osm_id}"})
    return places


def search_places(args: PlacesInput) -> tuple[str, dict]:
    center = _resolve(args.near, "near", args.near_choice) if args.near else None
    if args.category and center:
        places = _nearby(center, args.category, args.query)
    else:
        places = _photon(args.query or "", limit=args.limit, near=center) if center else _place_matches(args.query or "", args.limit)
    if center:
        for place in places:
            place["distance_m"] = _distance(center, place)
        places = sorted((p for p in places if p["distance_m"] <= 4000), key=lambda p: p["distance_m"])
    places = places[:args.limit]
    message = f"找到 {len(places)} 个地点。" if places else "没有找到匹配的地点。"
    return message, {"places": places, "near": center, "category": args.category}


def plan_route(args: RouteInput, *, selected_destination: dict | None = None) -> tuple[str, dict]:
    origin = _resolve(args.origin, "origin", args.origin_choice)
    if selected_destination is None:
        destination = _resolve(args.destination, "destination", args.destination_choice)
    else:
        _point(selected_destination["lon"], selected_destination["lat"])
        destination = selected_destination
    stops = [origin, *(_resolve(value, "waypoint") for value in args.waypoints), destination]
    if all(_distance(origin, stop) < 5 for stop in stops[1:]):
        raise ProviderError("起点与终点过近")
    coordinates = ";".join(f"{p['lon']:.6f},{p['lat']:.6f}" for p in stops)
    base = os.getenv("CABINPILOT_OSRM_URL", "https://router.project-osrm.org").rstrip("/")
    body, fetched_at = fetch_json(
        f"{base}/route/v1/driving/{coordinates}",
        {"overview": "simplified", "geometries": "geojson", "steps": "false"},
        ttl=600, routing_demo=urlsplit(base).hostname == "router.project-osrm.org",
    )
    routes = body.get("routes")
    if body.get("code") != "Ok" or not routes:
        raise ProviderError("路线服务没有返回可达路径")
    route = routes[0]
    distance, seconds = float(route["distance"]), float(route["duration"])
    if not (math.isfinite(distance) and math.isfinite(seconds) and distance >= 0 and seconds >= 0):
        raise ProviderError("路线数据异常")
    points = [_point(*point[:2]) for point in route["geometry"]["coordinates"]]
    if len(points) < 2:
        raise ProviderError("路线数据缺少轨迹")
    if len(points) > 1500:
        points = [points[i*(len(points)-1)//1499] for i in range(1500)]
    data = {
        "origin": origin, "destination": destination, "waypoints": stops[1:-1],
        "distance_m": round(distance), "duration_s": round(seconds),
        "coordinates": [list(point) for point in points],
        "map_url": "https://www.openstreetmap.org/directions?" + urlencode({
            "engine": "fossgis_osrm_car", "route": f"{origin['lat']},{origin['lon']};{destination['lat']},{destination['lon']}",
        }),
        "fetched_at": fetched_at.isoformat(),
    }
    message = f"从{origin['name']}到{destination['name']}预计 {distance / 1000:.1f} 公里，约 {max(1, round(seconds/60))} 分钟。"
    return message, data
