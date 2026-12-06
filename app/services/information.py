"""Weather observations and sourced RSS search results."""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote, urlsplit

from app.services.contracts import NewsInput, WeatherInput, WebInput
from app.services.providers import ProviderError, fetch, fetch_json
from app.services.travel import choose_place

OPEN_METEO = "https://open-meteo.com/"
GOOGLE_NEWS = "https://news.google.com/"
ZAKER_NEWS = "https://skills.myzaker.com/"
BING = "https://www.bing.com/"

WEATHER_CODES = {
    0: "晴", 1: "大致晴朗", 2: "局部多云", 3: "阴",
    45: "雾", 48: "雾凇", 51: "小毛毛雨", 53: "毛毛雨", 55: "较强毛毛雨",
    56: "小冻雨", 57: "冻雨", 61: "小雨", 63: "中雨", 65: "大雨",
    66: "小冻雨", 67: "较强冻雨", 71: "小雪", 73: "中雪", 75: "大雪",
    77: "雪粒", 80: "小阵雨", 81: "阵雨", 82: "较强阵雨",
    85: "小阵雪", 86: "较强阵雪", 95: "雷阵雨", 96: "雷雨伴冰雹", 99: "雷雨伴较强冰雹",
}


def get_weather(args: WeatherInput) -> tuple[str, dict]:
    query = args.location.removesuffix("市") or args.location
    body, _ = fetch_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": query, "count": 5, "language": "zh", "format": "json"}, ttl=3600,
    )
    locations = [
        {"name": p["name"], "lat": p["latitude"], "lon": p["longitude"],
         "address": " · ".join(dict.fromkeys(p[k] for k in ("admin1", "admin2", "country") if p.get(k))),
         "url": f"https://www.geonames.org/{p['id']}/"}
        for p in body.get("results", [])
    ]
    capitals = [place for place, raw in zip(locations, body.get("results", []), strict=True)
                if place["name"] == query and raw.get("feature_code") in {"PPLC", "PPLA"}]
    location = capitals[0] if args.location_choice is None and len(capitals) == 1 else choose_place(
        query, locations, "location", args.location_choice,
    )
    body, fetched_at = fetch_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": location["lat"], "longitude": location["lon"], "timezone": "auto",
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": 3,
        }, ttl=300,
    )
    current = body["current"]
    daily = body["daily"]
    forecast = [
        {"date": date, "condition": WEATHER_CODES.get(code, "未知"),
         "max_c": high, "min_c": low, "rain_probability": rain}
        for date, code, high, low, rain in zip(
            daily["time"], daily["weather_code"], daily["temperature_2m_max"],
            daily["temperature_2m_min"], daily["precipitation_probability_max"], strict=True,
        )
    ]
    condition = WEATHER_CODES.get(current.get("weather_code"), "未知")
    data = {
        "location": location, "condition": condition, "temperature_c": current["temperature_2m"],
        "feels_like_c": current.get("apparent_temperature"), "humidity": current.get("relative_humidity_2m"),
        "wind_kmh": current.get("wind_speed_10m"), "observed_at": current["time"],
        "timezone": body.get("timezone"), "forecast": forecast, "fetched_at": fetched_at.isoformat(),
    }
    message = f"{location['name']}当前{condition}，{current['temperature_2m']:g}℃。"
    return message, data


def _plain(text: str | None, limit: int) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", text)).split())[:limit]


def _link(value: str | None) -> str | None:
    url = (value or "").strip()
    try:
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username and len(url) <= 3000:
            return url
    except ValueError:
        pass
    return None


def _feed(url: str, params: dict, limit: int) -> dict:
    payload, fetched_at = fetch(url, params, ttl=300)
    if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)", payload, flags=re.IGNORECASE):
        raise ProviderError("资讯源返回异常 XML")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ProviderError("资讯源返回异常 XML") from exc
    channel = root.find("channel")
    if channel is None:
        raise ProviderError("资讯源响应不是 RSS")
    items, seen = [], set()
    for node in channel.findall("item"):
        link = _link(node.findtext("link"))
        title = _plain(node.findtext("title"), 200)
        if not link or link in seen or not title:
            continue
        seen.add(link)
        items.append({
            "title": title, "url": link, "publisher": _plain(node.findtext("source"), 90),
            "published_at": _plain(node.findtext("pubDate"), 80),
            "snippet": _plain(node.findtext("description"), 240),
        })
        if len(items) == limit:
            break
    return {"items": items, "fetched_at": fetched_at.isoformat()}


def get_google_news(args: NewsInput) -> tuple[str, dict]:
    params = {"hl": "zh-CN", "gl": "CN", "ceid": "CN:zh-Hans"}
    if args.topic:
        params["q"] = args.topic
    url = "https://news.google.com/rss/search" if args.topic else "https://news.google.com/rss"
    data = _feed(url, params, args.limit)
    count = len(data["items"])
    message = f"找到 {count} 条新闻。" if count else "目前没有匹配的新闻。"
    return message, {**data, "topic": args.topic}


def get_news(args: NewsInput) -> tuple[str, dict]:
    endpoint = "search" if args.topic else "hot"
    params = {"v": "1.0.6"}
    if args.topic:
        params["keyword"] = args.topic
    body, fetched_at = fetch_json(f"{ZAKER_NEWS}api/v1/article/{endpoint}", params, ttl=300)
    payload = body.get("data")
    if str(body.get("stat")) != "1" or not isinstance(payload, dict) or not isinstance(payload.get("list"), list):
        raise ProviderError("ZAKER 新闻响应异常，请稍后重试")

    items, seen = [], set()
    for row in payload["list"]:
        if not isinstance(row, dict):
            continue
        title = _plain(row.get("title"), 200)
        if not title or title in seen:
            continue
        seen.add(title)
        item = {"title": title, "publisher": _plain(row.get("author"), 90),
                "published_at": _plain(row.get("publish_time"), 80), "snippet": _plain(row.get("summary"), 240)}
        url = _link(row["url"]) if isinstance(row.get("url"), str) else None
        if url:
            item["url"] = url
        items.append(item)
        if len(items) == args.limit:
            break

    count = len(items)
    message = f"找到 {count} 条新闻。" if count else "目前没有匹配的新闻。"
    return message, {"items": items, "topic": args.topic, "fetched_at": fetched_at.isoformat()}


def search_web(args: WebInput) -> tuple[str, dict]:
    params = {"q": args.query, "format": "rss"}
    try:
        data = _feed("https://www.bing.com/search", params, args.limit)
    except ProviderError:
        data = None
    if data and data["items"]:
        return f"找到 {len(data['items'])} 条网页结果。", {**data, "query": args.query}
    domain = "zh.wikipedia.org" if re.search(r"[\u4e00-\u9fff]", args.query) else "en.wikipedia.org"
    url = f"https://{domain}"
    try:
        body, fetched_at = fetch_json(f"{url}/w/rest.php/v1/search/page", {"q": args.query, "limit": args.limit}, ttl=600)
    except ProviderError:
        if data is None:
            raise
        return "目前没有匹配的网页结果。", {**data, "query": args.query}
    items = [
        {"title": _plain(page["title"], 200), "url": f"{url}/wiki/{quote(page['key'], safe='')}",
         "publisher": "维基百科", "published_at": "", "snippet": _plain(page.get("excerpt"), 240)}
        for page in body.get("pages", [])[:args.limit]
    ]
    data = {"items": items, "fetched_at": fetched_at.isoformat(), "source_override": {"name": "维基百科", "url": url}}
    count = len(data["items"])
    message = f"网页搜索没有返回结果，找到 {count} 条维基百科条目。" if count else "网页和百科检索都没有找到匹配结果。"
    return message, {**data, "query": args.query}
