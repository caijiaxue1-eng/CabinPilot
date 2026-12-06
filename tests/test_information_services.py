from datetime import datetime, timezone
import json
import ssl
from urllib.parse import parse_qs, urlsplit

import certifi
from fastapi.testclient import TestClient
import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agent.graph import build_agent
from app.services import information, providers, travel
from app.services.contracts import NewsInput, PlacesInput, RouteInput, WeatherInput, WebInput
from app.services.gateway import execute_service
from app.services.providers import ProviderError, ProviderRequestError
from app.tools import services as service_tools
from app.web_api.main import create_app


TIME = datetime(2026, 11, 19, tzinfo=timezone.utc)


def _place(name, lat, lon):
    return {"name": name, "address": f"{name}街道", "lat": lat, "lon": lon, "url": "https://www.openstreetmap.org/"}


def test_route_api_returns_real_provider_geometry_and_clarifies(monkeypatch):
    monkeypatch.delenv("CABINPILOT_MAP_PROVIDER", raising=False)
    seen = []

    def get(url, params, **kwargs):
        seen.append((url, params))
        return {
            "code": "Ok",
            "routes": [{"distance": 4200, "duration": 720,
                        "geometry": {"coordinates": [[120.15, 30.25], [120.16, 30.26], [120.21, 30.29]]}}],
        }, TIME

    def places(query):
        if query == "西湖":
            return [_place("西湖", 30.25, 120.15), _place("西湖", 29, 119)]
        if query == "断桥":
            return [_place("断桥", 30.26, 120.16)]
        return [_place("杭州东站", 30.29, 120.21)]

    monkeypatch.setattr(travel, "_place_matches", places)
    monkeypatch.setattr(travel, "fetch_json", get)
    with TestClient(create_app("demo")) as client:
        endpoint = "/api/services"
        args = {"origin": "西湖", "destination": "杭州东站", "waypoints": ["断桥"]}
        first = client.post(endpoint, json={"service": "plan_route", "args": args}).json()
        assert first["status"] == "clarify" and not seen
        assert first["data"]["candidates"][0]["choice"] == 1
        second = client.post(endpoint, json={"service": "plan_route", "args": {**args, "origin_choice": 1}}).json()
        assert second["success"] is True and second["data"]["distance_m"] == 4200
        assert second["data"]["coordinates"][0] == [120.15, 30.25]
        assert second["data"]["waypoints"][0]["name"] == "断桥"
        assert "120.150000,30.250000;120.160000,30.260000;120.210000,30.290000" in seen[0][0]
        invalid = client.post(endpoint, json={"service": "plan_route", "args": {"origin": "西湖"}})
        assert invalid.status_code == 422


def test_osm_network_failure_preserves_unavailable_and_offers_map_link(monkeypatch):
    monkeypatch.setenv("CABINPILOT_MAP_PROVIDER", "osm")

    def down(*args, **kwargs):
        raise ProviderRequestError("连接 photon.komoot.io 超时")

    monkeypatch.setattr(travel, "fetch_json", down)
    example = execute_service("plan_route", RouteInput(origin="杭州西湖", destination="杭州东站"))
    assert example["status"] == "unavailable" and not example["success"]
    assert "photon.komoot.io" in example["message"]
    assert example["data"]["show_route_example"]
    assert "coordinates" not in example["data"]
    other = execute_service("plan_route", RouteInput(origin="北京南站", destination="五道口", waypoints=["西单"]))
    url = urlsplit(other["data"]["map_url"])
    assert url.hostname == "uri.amap.com" and parse_qs(url.query)["keyword"] == ["五道口"]
    assert "北京南站" in other["data"]["fallback_hint"] and "西单" in other["data"]["fallback_hint"]
    assert not other["data"]["show_route_example"]


def test_map_http_failure_reports_host_and_keeps_tls_verification(monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setenv("CABINPILOT_SERVICES_PROXY", "http://127.0.0.1:7897")
    original = httpx.Client

    def client(*, verify, proxy, **kwargs):
        assert isinstance(verify, ssl.SSLContext) and verify.verify_mode == ssl.CERT_REQUIRED and verify.check_hostname
        assert proxy == "http://127.0.0.1:7897"
        transport = httpx.MockTransport(lambda request: httpx.Response(403, request=request))
        return original(transport=transport, verify=verify, **kwargs)

    monkeypatch.setattr(providers.httpx, "Client", client)
    monkeypatch.setenv("CABINPILOT_MAP_PROVIDER", "osm")
    result = execute_service("plan_route", RouteInput(origin="上海虹桥站", destination="上海站"))
    assert result["status"] == "unavailable" and "photon.komoot.io 返回 HTTP 403" in result["message"]
    assert result["data"]["fallback_hint"]


def test_compact_city_name_prefers_matching_locality(monkeypatch):
    def photon(query, **kwargs):
        if query == "杭州西湖":
            return [dict(_place("杭州西湖", 22.7, 120.3), city="高雄", is_station=False)]
        assert query == "杭州 西湖"
        return [dict(_place("西湖", 30.25, 120.15), city="杭州市", is_station=False)]

    monkeypatch.setattr(travel, "_photon", photon)
    assert travel._resolve("杭州西湖", "origin")["city"] == "杭州市"


def test_compact_city_name_can_use_unqualified_geocoder_query(monkeypatch):
    responses = {
        "杭州西湖": [dict(_place("杭州西湖", 22.7, 120.3), city="高雄市", is_station=False)],
        "杭州 西湖": [],
        "西湖": [dict(_place("西湖区", 30.3, 120.13), city="杭州市", is_station=False),
               dict(_place("西湖", 30.25, 120.15), city="杭州市", is_station=False),
               dict(_place("西湖", 26.10, 119.28), city="福州市", is_station=False)],
    }
    monkeypatch.setattr(travel, "_photon", lambda query, **kwargs: responses[query])
    assert travel._resolve("杭州西湖", "origin")["city"] == "杭州市"


def test_demo_chat_plans_route_after_origin_and_candidate_selection(monkeypatch):
    monkeypatch.setenv("CABINPILOT_MAP_PROVIDER", "osm")
    route_queries = []

    def get(url, params, **kwargs):
        route_queries.append((url, params))
        return {"code": "Ok", "routes": [{"distance": 4200, "duration": 720, "geometry": {
            "coordinates": [[120.15, 30.25], [120.21, 30.29]],
        }}]}, TIME

    def places(query):
        if query == "西湖":
            return [_place("西湖", 30.25, 120.15), _place("西湖", 29, 119)]
        return [_place("杭州东站", 30.29, 120.21)]

    monkeypatch.setattr(travel, "_place_matches", places)
    monkeypatch.setattr(travel, "fetch_json", get)
    with TestClient(create_app("demo")) as client:
        def chat(message, thread="test"):
            return client.post("/api/chat", json={"message": message, "thread_id": thread}).json()

        assert "从哪里出发" in chat("导航去杭州东站")["reply"]
        assert not chat("从西湖出发", thread="other").get("service_results")
        clarification = chat("从西湖出发")["service_results"][0]
        assert clarification["data"]["field"] == "origin"
        assert not chat("选第一个", thread="other").get("service_results")
        assert not route_queries
        route = chat("选第一个")["service_results"][0]
        assert route["status"] == "ok"
        assert route["data"]["coordinates"] == [[120.15, 30.25], [120.21, 30.29]]
        assert "120.150000,30.250000;120.210000,30.290000" in route_queries[0][0]
        assert not chat("不要导航去杭州东站").get("service_results")


def test_nearby_results_are_sorted_and_filtered(monkeypatch):
    monkeypatch.setenv("CABINPILOT_MAP_PROVIDER", "osm")
    monkeypatch.setattr(travel, "_resolve", lambda *args: _place("西湖", 30.25, 120.15))
    monkeypatch.setattr(travel, "_nearby", lambda *args: [
        _place("区外", 29, 120.15), _place("较远", 30.26, 120.15), _place("最近", 30.251, 120.15),
    ])
    result = execute_service("search_places", PlacesInput(near="西湖", category="cafe", limit=2))
    places = result["data"]["places"]
    assert [p["name"] for p in places] == ["最近", "较远"]
    assert places[0]["distance_m"] < places[1]["distance_m"]


def test_weather_prefers_capital_and_returns_source(monkeypatch):
    def get(url, params, **kwargs):
        if "/search" in url:
            return {"results": [
                {"id": 1, "name": "北京", "latitude": 40, "longitude": 116, "feature_code": "PPLC"},
                {"id": 2, "name": "北京", "latitude": 32, "longitude": 107, "feature_code": "PPL"},
            ]}, TIME
        assert params["latitude"] == 40
        return {"current": {"temperature_2m": 6, "weather_code": 3, "time": "2026-11-19T11:00"},
                "daily": {"time": ["2026-11-19"], "weather_code": [3], "temperature_2m_max": [9],
                          "temperature_2m_min": [0], "precipitation_probability_max": [10]},
                "timezone": "Asia/Shanghai"}, TIME

    monkeypatch.setattr(information, "fetch_json", get)
    result = execute_service("get_weather", WeatherInput(location="北京市"))
    assert result["source"]["name"] == "Open-Meteo"
    assert result["data"]["condition"] == "阴"
    assert result["data"]["forecast"][0]["max_c"] == 9


def test_news_uses_source_links_and_handles_provider_failure(monkeypatch):
    monkeypatch.setenv("CABINPILOT_NEWS_PROVIDER", "google")
    xml = b"""<rss><channel>
    <item><title>Test</title><link>https://example.com/n</link><source>Paper</source><description>&lt;b&gt;Summary&lt;/b&gt;</description></item>
    <item><title>Test duplicate</title><link>https://example.com/n</link></item>
    <item><title>Not a source</title><link>javascript:alert(1)</link></item>
    </channel></rss>"""
    monkeypatch.setattr(information, "fetch", lambda *args, **kwargs: (xml, TIME))
    result = execute_service("get_news", NewsInput())
    assert len(result["data"]["items"]) == 1
    assert result["data"]["items"][0]["snippet"] == "Summary"

    def down(*args, **kwargs):
        raise ProviderError("上游连接失败")

    monkeypatch.setattr(information, "fetch", down)
    failed = execute_service("get_news", NewsInput())
    assert failed["status"] == "unavailable" and failed["data"] == {}


def test_web_empty_feed_labels_encyclopedia_fallback(monkeypatch):
    monkeypatch.setattr(information, "fetch", lambda *args, **kwargs: (b"<rss><channel/></rss>", TIME))
    monkeypatch.setattr(information, "fetch_json", lambda *args, **kwargs: ({
        "pages": [{"title": "北京科技大学", "key": "北京科技大学", "excerpt": "<b>北京</b>的大学"}],
    }, TIME))
    result = execute_service("search_web", WebInput(query="北京科技大学"))
    assert result["source"]["name"] == "维基百科"
    assert result["data"]["items"][0]["snippet"] == "北京 的大学"


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    def bind_tools(self, tools):
        self.names = {tool.name for tool in tools}
        return self

    def invoke(self, messages):
        self.inputs.append(messages)
        return next(self.responses)


def _tool_call(name, args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "service"}])


def _real_app(model, monkeypatch, **options):
    store = InMemoryStore()
    app = create_app("real")
    app.state.service.engine.agent = build_agent(
        llm=model, memory_store=store, checkpointer=InMemorySaver(), enable_services=True, **options,
    )
    monkeypatch.setattr("app.memory.store.get_memory_store", lambda: store)
    return app


def test_real_chat_combines_explicit_origin_and_previous_destination(monkeypatch):
    monkeypatch.setenv("CABINPILOT_MAP_PROVIDER", "osm")
    calls = []

    def execute(name, args):
        calls.append((name, args.origin, args.destination))
        return {"kind": name, "label": "路线规划", "source": {"name": "OSM", "url": "https://www.openstreetmap.org/"},
                "status": "ok", "success": True, "message": "路线已规划。",
                "data": {"coordinates": [[120.15, 30.25], [120.21, 30.29]]}}

    model = ScriptedModel()
    monkeypatch.setattr(service_tools, "execute_service", execute)
    with TestClient(_real_app(model, monkeypatch, intent_mode="active")) as client:
        first = client.post("/api/chat", json={"message": "导航去杭州东站"}).json()
        assert "从哪里出发" in first["reply"] and not calls
        route = client.post("/api/chat", json={"message": "从杭州西湖出发"}).json()
        assert route["service_results"][0]["status"] == "ok"
    assert calls == [("plan_route", "杭州西湖", "杭州东站")]
    assert not model.inputs


def test_chat_service_choice_uses_previous_verified_candidates(monkeypatch):
    calls = []

    def execute(name, args):
        calls.append(args)
        base = {"kind": name, "label": "路线规划", "source": {"name": "OSM", "url": "https://www.openstreetmap.org/"}}
        if not args.origin_choice:
            return {**base, "success": False, "status": "clarify", "message": "请选择出发地。",
                    "data": {"field": "origin", "candidates": [dict(_place("西湖", 30.25, 120.15), choice=1)]}}
        return {**base, "success": True, "status": "ok", "message": "路线已规划。",
                "data": {"coordinates": [[120.15, 30.25], [120.21, 30.29]]}}

    monkeypatch.setattr(service_tools, "execute_service", execute)
    model = ScriptedModel(
        _tool_call("plan_route", {"origin": "西湖", "destination": "杭州东站"}),
        AIMessage(content="请选择出发地。"), AIMessage(content="路线已规划。"),
    )
    app = _real_app(model, monkeypatch, intent_mode="baseline")
    with TestClient(app) as client:
        first = client.post("/api/chat", json={"message": "从西湖到杭州东站，规划驾车路线"}).json()
        second = client.post("/api/chat", json={"message": "选第一个"}).json()
    assert "plan_route" in model.names and "set_climate" in model.names
    assert first["service_results"][0]["status"] == "clarify"
    assert second["service_results"][0]["data"]["coordinates"][1][0] == 120.21
    assert [call.origin_choice for call in calls] == [None, 1]
    tool_result = model.inputs[-1][-1]
    assert isinstance(tool_result, ToolMessage)
    assert "coordinates" not in json.loads(tool_result.content)["data"]


def test_chat_denies_unrelated_outbound_tool_without_querying(monkeypatch):
    def should_not_call(*args, **kwargs):
        raise AssertionError("unrequested private terms reached the provider")

    monkeypatch.setattr(service_tools, "execute_service", should_not_call)
    model = ScriptedModel(
        _tool_call("search_web", {"query": "unrequested private text"}), AIMessage(content="请给出要搜索的内容。"),
    )
    with TestClient(_real_app(model, monkeypatch)) as client:
        response = client.post("/api/chat", json={"message": "帮我查一下新能源汽车"}).json()
    assert response["service_results"] == []
    assert any("QUERY_NOT_REQUESTED" in item["detail"] for item in response["trace"])


def test_chat_does_not_reverse_route_endpoints(monkeypatch):
    def should_not_call(*args, **kwargs):
        raise AssertionError("a reversed route reached the provider")

    monkeypatch.setattr(service_tools, "execute_service", should_not_call)
    model = ScriptedModel(
        _tool_call("plan_route", {"origin": "杭州东站", "destination": "西湖"}),
        AIMessage(content="请确认起终点。"),
    )
    with TestClient(_real_app(model, monkeypatch, intent_mode="baseline")) as client:
        response = client.post("/api/chat", json={"message": "从西湖到杭州东站怎么走"}).json()
    assert not response["service_results"]
    assert any("QUERY_NOT_REQUESTED" in item["detail"] for item in response["trace"])
