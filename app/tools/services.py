"""Read-only service tools. Rich route geometry stays out of the model context."""
from __future__ import annotations

import json

from langchain_core.tools import tool

from app.services.contracts import Category, NewsInput, PlacesInput, RouteInput, WeatherInput, WebInput
from app.services.gateway import execute_service


def _output(name, args, **kwargs) -> tuple[str, dict]:
    result = execute_service(name, args, **kwargs)
    data = {key: value for key, value in result["data"].items() if key != "coordinates"}
    return json.dumps({**result, "data": data}, ensure_ascii=False), result


def invoke_selected_route(call: dict, destination: dict):
    """Invoke the route service using a verified place from this conversation."""
    from langchain_core.messages import ToolMessage

    args = RouteInput.model_validate(call["args"])
    content, result = _output("plan_route", args, selected_destination=destination)
    return ToolMessage(content=content, artifact=result, name=call["name"], tool_call_id=call["id"])


@tool(args_schema=RouteInput, response_format="content_and_artifact")
def plan_route(origin: str, destination: str, waypoints: list[str] | None = None,
               origin_choice: int | None = None, destination_choice: int | None = None):
    """Plan a driving route between named places; requires a stated origin and destination."""
    return _output("plan_route", RouteInput(
        origin=origin, destination=destination, waypoints=waypoints or [],
        origin_choice=origin_choice, destination_choice=destination_choice,
    ))


@tool(args_schema=PlacesInput, response_format="content_and_artifact")
def search_places(query: str | None = None, near: str | None = None, category: Category | None = None,
                  near_choice: int | None = None, limit: int = 5):
    """Look up a place name, or find a category of places near a named landmark."""
    return _output("search_places", PlacesInput(query=query, near=near, category=category, near_choice=near_choice, limit=limit))


@tool(args_schema=WeatherInput, response_format="content_and_artifact")
def get_weather(location: str, location_choice: int | None = None):
    """Get current conditions and three days of weather for a named place."""
    return _output("get_weather", WeatherInput(location=location, location_choice=location_choice))


@tool(args_schema=NewsInput, response_format="content_and_artifact")
def get_news(topic: str | None = None, limit: int = 5):
    """Find news headlines with sources and dates. Omit topic for general headlines."""
    return _output("get_news", NewsInput(topic=topic, limit=limit))


@tool(args_schema=WebInput, response_format="content_and_artifact")
def search_web(query: str, limit: int = 5):
    """Search the web by query and return source links and short snippets."""
    return _output("search_web", WebInput(query=query, limit=limit))


SERVICE_TOOLS = [plan_route, search_places, get_weather, get_news, search_web]
