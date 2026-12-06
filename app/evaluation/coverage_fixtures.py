"""Deterministic provider responses for the expanded coverage suite."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from urllib.parse import urlsplit
from xml.etree.ElementTree import Element, SubElement, tostring

from app.services.providers import ProviderError


CAPTURED_AT = datetime(2026, 11, 19, 6, tzinfo=timezone.utc)

CITIES = {
    "上海": (31.230, 121.470, 18.5, 1),
    "杭州": (30.250, 120.150, 16.0, 3),
    "武汉": (30.590, 114.300, 14.0, 61),
    "南京": (32.060, 118.790, 13.5, 45),
    "成都": (30.570, 104.060, 15.0, 3),
    "深圳": (22.540, 114.060, 25.5, 0),
    "重庆": (29.560, 106.550, 17.0, 51),
}
PLACES = {
    "上海站": [("上海市", 121.455, 31.249)],
    "上海科技馆": [("上海市", 121.544, 31.220)],
    "虹桥站": [("上海市", 121.327, 31.195)],
    "世纪公园": [("上海市", 121.551, 31.213)],
    "人民公园": [("广州市", 113.266, 23.132), ("上海市", 121.473, 31.231)],
    "武林广场": [("杭州市", 120.166, 30.274)],
    "杭州东站": [("杭州市", 120.211, 30.291)],
    "东湖": [("武汉市", 114.387, 30.544), ("绍兴市", 120.623, 30.010)],
    "武汉站": [("武汉市", 114.422, 30.607)],
    "光谷广场": [("武汉市", 114.398, 30.506)],
    "南京南站": [("南京市", 118.798, 31.970)],
    "新街口": [("南京市", 118.784, 32.042)],
    "成都东站": [("成都市", 104.142, 30.630)],
    "天府广场": [("成都市", 104.066, 30.657)],
    "文化公园": [("成都市", 104.045, 30.665)],
    "深圳北站": [("深圳市", 114.030, 22.610)],
    "深圳会展中心": [("深圳市", 114.059, 22.528)],
    "中心公园": [("天津市", 117.205, 39.129), ("深圳市", 114.082, 22.548)],
    "重庆北站": [("重庆市", 106.549, 29.603)],
    "解放碑": [("重庆市", 106.577, 29.557)],
}
ROUTE_DATA = [
    ([("上海站", 0), ("上海科技馆", 0)], 14000, 1500),
    ([("虹桥站", 0), ("世纪公园", 0)], 25900, 2700),
    ([("人民公园", 1), ("上海科技馆", 0)], 9800, 1320),
    ([("上海站", 0), ("世纪公园", 0), ("上海科技馆", 0)], 17300, 1740),
    ([("武林广场", 0), ("杭州东站", 0)], 8100, 1080),
    ([("东湖", 0), ("武汉站", 0)], 9400, 1260),
    ([("光谷广场", 0), ("武汉站", 0)], 17100, 2100),
    ([("南京南站", 0), ("新街口", 0)], 12000, 1440),
    ([("成都东站", 0), ("天府广场", 0)], 10500, 1440),
    ([("文化公园", 0), ("天府广场", 0)], 3600, 660),
    ([("中心公园", 1), ("深圳北站", 0)], 14800, 1680),
    ([("深圳北站", 0), ("深圳会展中心", 0)], 15100, 1560),
    ([("重庆北站", 0), ("解放碑", 0)], 12200, 1800),
]
ROUTES = {}
for stops, distance, duration in ROUTE_DATA:
    points = [PLACES[name][candidate][1:] for name, candidate in stops]
    key = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in points)
    ROUTES[key] = (distance, duration, points)

AMENITIES = {
    "charging_station": "评测快充站", "parking": "评测停车场",
    "cafe": "评测咖啡店", "restaurant": "评测餐馆", "fuel": "评测加油站",
}

ENDPOINTS = {
    "CABINPILOT_MAP_PROVIDER": "osm",
    "CABINPILOT_NEWS_PROVIDER": "google",
    "CABINPILOT_PHOTON_URL": "https://photon.komoot.io/api/",
    "CABINPILOT_OSRM_URL": "https://router.project-osrm.org",
    "CABINPILOT_OVERPASS_URL": "https://overpass-api.de/api/interpreter",
}


def _endpoint(host):
    if host == "geocoding-api.open-meteo.com":
        return "geocode"
    if host == "api.open-meteo.com":
        return "weather"
    if host == "photon.komoot.io":
        return "places"
    if host == "overpass-api.de":
        return "nearby"
    if host == "router.project-osrm.org":
        return "route"
    if host == "news.google.com":
        return "news"
    if host == "www.bing.com":
        return "search"
    if host in {"zh.wikipedia.org", "en.wikipedia.org"}:
        return "wiki"
    return "unsupported"


def _rss(query, outlet, *, empty=False):
    root = Element("rss")
    channel = SubElement(root, "channel")
    if not empty:
        item = SubElement(channel, "item")
        fields = {
            "title": f"{query}评测摘要",
            "link": "https://example.com/cabinpilot-fixture",
            "source": outlet,
            "pubDate": "Thu, 19 Nov 2026 06:00:00 GMT",
            "description": "这是用于核对工具结果和来源的合成条目。",
        }
        for field, value in fields.items():
            SubElement(item, field).text = value
    return tostring(root, encoding="utf-8")


def _features(query, category=None, center=None):
    if center is not None and category:
        return [{
            "geometry": {"coordinates": [center[0] + 0.004, center[1]]},
            "properties": {"name": AMENITIES.get(category, "评测地点"),
                           "osm_type": "N", "osm_id": 900, "osm_key": "amenity",
                           "osm_value": category},
        }]
    return [
        {"geometry": {"coordinates": [lon, lat]},
         "properties": {"name": query, "city": city, "country": "中国",
                        "osm_type": "N", "osm_id": 100 + index,
                        "osm_key": "railway" if query.endswith("站") else "leisure",
                        "osm_value": "station" if query.endswith("站") else "park"}}
        for index, (city, lon, lat) in enumerate(PLACES.get(query, []))
    ]


def _weather(params):
    target = next((city for city in CITIES.values()
                   if city[:2] == (params.get("latitude"), params.get("longitude"))), None)
    if not target:
        raise ProviderError("评测天气夹具不含该坐标")
    _, _, temp, code = target
    return {
        "timezone": "Asia/Shanghai",
        "current": {"time": "2026-11-19T14:00", "temperature_2m": temp, "weather_code": code},
        "daily": {
            "time": ["2026-11-19", "2026-11-20", "2026-11-21"],
            "weather_code": [code, 1, 3],
            "temperature_2m_max": [temp + 3, temp + 1, temp + 2],
            "temperature_2m_min": [temp - 4, temp - 2, temp - 3],
            "precipitation_probability_max": [70 if code >= 51 else 0, 5, 10],
        },
    }


class CoverageProvider:
    def __init__(self, faults):
        self.faults = faults
        self.requests = []

    def fetch(self, url, params, **_options):
        parsed = urlsplit(url)
        endpoint = _endpoint(parsed.hostname)
        mode = self.faults.get(endpoint, "normal")
        entry = {"endpoint": endpoint, "path": parsed.path, "mode": mode}
        self.requests.append(entry)
        if mode == "timeout":
            raise ProviderError("评测注入上游连接超时")
        if mode == "malformed":
            return b"<rss broken", CAPTURED_AT
        if endpoint == "news":
            return _rss(params.get("q") or "综合新闻", "评测新闻编辑部", empty=mode == "empty"), CAPTURED_AT
        if endpoint == "search":
            return _rss(params.get("q") or "网页", "评测网页", empty=mode == "empty"), CAPTURED_AT

        payload = self._json_payload(endpoint, parsed.path, params, mode)
        return json.dumps(payload, ensure_ascii=False).encode("utf-8"), CAPTURED_AT

    def _json_payload(self, endpoint, path, params, mode):
        if mode == "missing_fields":
            return {}
        if endpoint == "geocode":
            name = params.get("name")
            city = CITIES.get(name) if mode != "empty" else None
            return {"results": [] if not city else [{
                "id": list(CITIES).index(name) + 1, "name": name,
                "latitude": city[0], "longitude": city[1],
                "admin1": name + "市", "country": "中国", "feature_code": "PPLA",
            }]}
        if endpoint == "weather":
            return _weather(params)
        if endpoint == "places":
            category = str(params.get("osm_tag") or "").removeprefix("amenity:")
            center = (params["lon"], params["lat"]) if "lon" in params else None
            return {"features": [] if mode == "empty" else
                    _features(params.get("q"), category, center)}
        if endpoint == "nearby":
            match = re.search(r'amenity"="([^"]+)".*?around:\d+,([^,]+),([^)]+)', params["data"])
            if mode == "empty" or not match:
                return {"elements": []}
            category, lat, lon = match.groups()
            return {"elements": [
                {"type": "node", "id": 901, "lat": float(lat), "lon": float(lon) + 0.004,
                 "tags": {"name": AMENITIES[category]}},
                {"type": "node", "id": 902, "lat": float(lat), "lon": float(lon) + 0.7,
                 "tags": {"name": "距离过远的评测地点"}},
            ]}
        if endpoint == "route":
            result = ROUTES.get(path.rsplit("/", 1)[-1]) if mode != "empty" else None
            if result is None:
                return {"code": "NoRoute", "routes": []}
            distance, duration, points = result
            return {"code": "Ok", "routes": [{"distance": distance, "duration": duration,
                    "geometry": {"coordinates": points}}]}
        if endpoint == "wiki":
            query = params["q"]
            return {"pages": [] if mode == "empty" else [{
                "title": f"{query}评测条目", "key": "CabinPilot评测条目",
                "excerpt": "合成百科查询结果。",
            }]}
        raise ProviderError("评测禁止访问未覆盖的外部端点")
