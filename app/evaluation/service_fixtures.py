"""Fixed provider responses for service weather and route evaluations."""

import json
from datetime import datetime, timezone
from urllib.parse import urlsplit

from app.services.providers import ProviderError


_FIXED_FETCHED_AT = datetime(2026, 11, 19, 6, tzinfo=timezone.utc)

_BEIJING = {
    "id": 1816670,
    "name": "北京",
    "latitude": 39.9,
    "longitude": 116.4,
    "admin1": "北京市",
    "country": "中国",
    "feature_code": "PPLC",
}

_BEIJING_WEATHER = {
    "timezone": "Asia/Shanghai",
    "current": {
        "time": "2026-11-19T14:00",
        "temperature_2m": 12.5,
        "weather_code": 0,
    },
    "daily": {
        "time": ["2026-11-19", "2026-11-20", "2026-11-21"],
        "weather_code": [0, 1, 3],
        "temperature_2m_max": [18, 17, 16],
        "temperature_2m_min": [9, 8, 8],
        "precipitation_probability_max": [0, 5, 10],
    },
}


def fetch_fixed_weather(url: str, params: dict, **_kwargs) -> tuple[bytes, datetime]:
    endpoint = urlsplit(url)
    if endpoint.hostname == "geocoding-api.open-meteo.com" and endpoint.path == "/v1/search":
        if params.get("name") != "北京":
            raise ProviderError("没有匹配的天气地点测试数据")
        payload = {"results": [_BEIJING]}
    elif endpoint.hostname == "api.open-meteo.com" and endpoint.path == "/v1/forecast":
        if (params.get("latitude"), params.get("longitude")) != (39.9, 116.4):
            raise ProviderError("没有匹配的天气预报测试数据")
        payload = _BEIJING_WEATHER
    else:
        raise ProviderError("没有匹配的天气测试数据")

    return json.dumps(payload).encode("utf-8"), _FIXED_FETCHED_AT


def fetch_weather_timeout(url: str, params: dict, **kwargs) -> tuple[bytes, datetime]:
    if url == "https://api.open-meteo.com/v1/forecast":
        raise ProviderError("模拟上游连接超时")

    return fetch_fixed_weather(url, params, **kwargs)


def _route_place(name: str, city: str, lon: float, lat: float) -> dict:
    return {
        "geometry": {"coordinates": [lon, lat]},
        "properties": {"name": name, "city": city, "country": "中国"},
    }


_ROUTE_PLACES = {
    "西湖": [
        _route_place("西湖", "杭州市", 120.15, 30.25),
        _route_place("西湖", "惠州市", 114.40, 23.09),
    ],
    "杭州东站": [_route_place("杭州东站", "杭州市", 120.21, 30.29)],
}


def fetch_fixed_route(url: str, params: dict, **_kwargs) -> tuple[bytes, datetime]:
    path = urlsplit(url).path
    query = params.get("q")

    if query in _ROUTE_PLACES:
        payload = {"features": _ROUTE_PLACES[query]}
    elif path == "/route/v1/driving/120.150000,30.250000;120.210000,30.290000":
        payload = {
            "code": "Ok",
            "routes": [
                {
                    "distance": 12400,
                    "duration": 1080,
                    "geometry": {
                        "coordinates": [[120.15, 30.25], [120.21, 30.29]],
                    },
                }
            ],
        }
    else:
        raise ProviderError("没有匹配的导航测试数据")

    return json.dumps(payload).encode("utf-8"), _FIXED_FETCHED_AT
