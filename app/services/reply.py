"""Deterministic replies grounded in structured service results."""
from __future__ import annotations

from app.evaluation.trace import decode_tool_content


def place_label(place: dict) -> str:
    city = place.get("city") or place.get("address") or ""
    name = place.get("name") or ""
    return name if not city or city in name else f"{city} · {name}"


def measurement(value, unit: str) -> str:
    return f"{value:g}{unit}" if type(value) in (int, float) else "暂无"


def service_reply(message, user_text: str = "") -> str:
    raw = message.artifact if isinstance(message.artifact, dict) else decode_tool_content(message.content)
    if not isinstance(raw, dict):
        return "本轮查询没有返回可用结果。"
    reply = raw.get("message") or "本轮查询没有返回可用结果。"
    source = raw.get("source") or {}
    data = raw.get("data") or {}
    status = raw.get("status")
    kind = raw.get("kind") or message.name
    if status == "clarify" and data.get("candidates"):
        candidates = [f"{i}. {place_label(place)}"
                      for i, place in enumerate(data["candidates"], 1)]
        reply += "\n" + "\n".join(candidates) + "\n请选择一个候选（例如“第一个”或城市名称）。"
    elif status == "ok" and kind == "get_weather":
        forecast = data.get("forecast") or []
        if "三天" in user_text or "3天" in user_text:
            displayed = forecast
        elif "明天" in user_text:
            displayed = forecast[1:2]
            if not displayed:
                reply += "\n暂无明天的预报数据。"
        else:
            displayed = forecast[:1]
        for item in displayed:
            reply += (f"\n{item['date']} {item['condition']}，最低 {measurement(item.get('min_c'), '℃')}，"
                      f"最高 {measurement(item.get('max_c'), '℃')}，"
                      f"降水概率 {measurement(item.get('rain_probability'), '%')}。")
    elif status == "ok" and kind == "search_places":
        for place in data.get("places") or []:
            reply += "\n" + place_label(place)
            if place.get("distance_m") is not None:
                reply += f"，距离约 {place['distance_m']} 米"
            if place.get("url"):
                reply += f"。{place['url']}"
    elif status == "ok" and kind in {"get_news", "search_web"}:
        for item in data.get("items") or []:
            reply += f"\n- {item.get('title', '')}"
            if item.get("snippet"):
                reply += f"。{item['snippet']}"
            if item.get("publisher"):
                reply += f"（{item['publisher']}）"
            if item.get("url"):
                reply += f" {item['url']}"
    elif status == "ok" and kind == "plan_route":
        if data.get("origin") and data.get("destination") and "distance_m" in data and "duration_s" in data:
            reply = (f"从{place_label(data['origin'])}到{place_label(data['destination'])}，"
                     f"约 {data['distance_m'] / 1000:.1f} 公里，预计行驶 "
                     f"{max(1, round(data['duration_s'] / 60))} 分钟。")
    if source.get("name"):
        reply += f"\n数据来源：{source['name']}。"
    return reply
