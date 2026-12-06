from datetime import datetime, timezone
import os
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
import httpx

from app.services import amap, information, providers
from app.services.contracts import RouteInput
from app.services.gateway import execute_service
from app.web_api.main import create_app


TIME = datetime(2026, 12, 4, tzinfo=timezone.utc)
TEST_KEY = "mock-amap-key-keep-on-server"
PNG = b"\x89PNG\r\n\x1a\n"


def poi(name, location, city="杭州市"):
    return {"name": name, "location": location, "cityname": city, "address": []}


class DomesticServicesTests(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"CABINPILOT_AMAP_KEY": TEST_KEY, "CABINPILOT_MAP_PROVIDER": "amap_web",
                                     "CABINPILOT_NEWS_PROVIDER": "zaker", "CABINPILOT_SERVICES_PROXY": ""})
        env.start()
        self.addCleanup(env.stop)
        self.client = self.enterContext(TestClient(create_app("demo")))

    def query(self, name, **args):
        response = self.client.post("/api/services", json={"service": name, "args": args})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(TEST_KEY, response.text)
        return response.json()

    def test_route_choice_and_v5_route_with_waypoint(self):
        with patch.object(amap, "fetch_json", side_effect=self.amap_response) as fetch:
            args = {"origin": "西湖", "destination": "杭州东站", "waypoints": ["断桥"]}
            choice = self.query("plan_route", **args)
            self.assertEqual(choice["source"]["name"], "高德地图")
            self.assertEqual(choice["status"], "clarify")
            self.assertEqual(choice["data"]["candidates"][1]["city"], "惠州市")
            self.assertEqual(fetch.call_count, 1)

            route = self.query("plan_route", **args, origin_choice=1)["data"]
            self.assertEqual(route["coordinate_system"], "gcj02")
            self.assertEqual(route["coordinates"], [[120.15, 30.25], [120.16, 30.26], [120.21, 30.29]])
            self.assertEqual((route["distance_m"], route["duration_s"]), (4800, 650))
            self.assertEqual(parse_qs(urlsplit(route["map_url"]).query)["via"], ["120.160000,30.260000"])
            self.assertEqual(route["waypoints"][0]["name"], "断桥")
            self.assertEqual(fetch.call_args.args[0], f"{amap.API}/v5/direction/driving")
            self.assertEqual(fetch.call_args.args[1]["show_fields"], "cost,polyline")

    def test_nearby_search_and_verified_destination_use_same_coordinates(self):
        with patch.object(amap, "fetch_json", side_effect=self.amap_response) as fetch:
            nearby = self.query("search_places", near="杭州东站", category="charging_station")
            place = nearby["data"]["places"][0]
            self.assertEqual(place["name"], "东站充电站")
            self.assertEqual(place["coordinate_system"], "gcj02")
            self.assertEqual(fetch.call_args.args[1]["types"], "011100")
            self.assertEqual(fetch.call_args.args[1]["location"], "120.210000,30.290000")
            fetch.reset_mock()

            args = RouteInput(origin="西湖", destination=place["name"], origin_choice=1)
            result = execute_service("plan_route", args, selected_destination=place)
            self.assertTrue(result["success"])
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(fetch.call_args.args[1]["destination"], "120.211000,30.290000")

            with patch.dict(os.environ, {"CABINPILOT_MAP_PROVIDER": "osm"}):
                mismatch = execute_service("plan_route", args, selected_destination=place)
            self.assertEqual(mismatch["status"], "unavailable")
            self.assertIn("重新搜索", mismatch["message"])
            self.assertEqual(fetch.call_count, 2)

    def test_amap_key_and_preview_errors(self):
        with patch.dict(os.environ, {"CABINPILOT_MAP_PROVIDER": "amap_web", "CABINPILOT_AMAP_KEY": ""}):
            missing = self.query("plan_route", origin="西湖", destination="杭州东站")
            self.assertEqual(missing["status"], "unavailable")
            self.assertIn("CABINPILOT_AMAP_KEY", missing["message"])

        with patch.object(amap, "fetch_json", return_value=({"status": "0", "infocode": "10001", "info": TEST_KEY}, TIME)):
            rejected = self.query("search_places", query="西湖")
            self.assertEqual(rejected["status"], "unavailable")
            self.assertIn("10001", rejected["message"])

        with patch.object(amap, "fetch", return_value=(PNG, TIME)) as mock:
            endpoint = "/api/services/amap/preview"
            image = self.client.get(endpoint, params={"path": "120.15,30.25;120.21,30.29"})
            self.assertEqual(image.status_code, 200)
            self.assertEqual(image.headers["content-type"], "image/png")
            self.assertEqual(image.content, PNG)
            self.assertIn("120.150000,30.250000;120.210000,30.290000", mock.call_args.args[1]["paths"])
            self.assertEqual(self.client.get(endpoint, params={"path": "199,40;120,30"}).status_code, 422)
            self.assertEqual(mock.call_count, 1)

    def test_outbound_http_logs_redact_amap_key(self):
        client = httpx.Client
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"status": "1"}))
        with (patch.object(providers, "proxy_bypass", return_value=True),
              patch.object(providers.httpx, "Client", side_effect=lambda **kwargs: client(transport=transport, **kwargs)),
              self.assertLogs("httpx", level="INFO") as messages):
            providers.fetch_json(f"{amap.API}/v3/place/text", {"key": TEST_KEY, "keywords": "测试"}, ttl=0)
        text = "\n".join(messages.output)
        self.assertIn("key=REDACTED", text)
        self.assertNotIn(TEST_KEY, text)

    def test_zaker_headlines_and_keyword_results(self):
        title = {"title": "测试新闻", "author": "测试媒体", "summary": "<b>测试摘要</b>",
                 "publish_time": "2026-12-04 09:00:00"}
        with patch.object(information, "fetch_json") as fetch:
            fetch.return_value = ({"stat": 1, "data": {"list": [
                {**title, "url": "https://example.com/article"}, title,
            ]}}, TIME)
            hot = self.query("get_news")
            self.assertEqual(hot["source"]["name"], "ZAKER 新闻")
            self.assertTrue(fetch.call_args.args[0].endswith("/hot"))
            self.assertEqual(len(hot["data"]["items"]), 1)
            self.assertEqual(hot["data"]["items"][0]["url"], "https://example.com/article")

            fetch.return_value = ({"stat": 1, "data": {"list": [title]}}, TIME)
            result = self.query("get_news", topic="新能源汽车", limit=1)
            self.assertTrue(fetch.call_args.args[0].endswith("/search"))
            self.assertEqual(fetch.call_args.args[1]["keyword"], "新能源汽车")
            self.assertNotIn("url", result["data"]["items"][0])
            self.assertEqual(result["data"]["items"][0]["snippet"], "测试摘要")

            fetch.return_value = ({"stat": 0, "msg": "错误"}, TIME)
            self.assertEqual(self.query("get_news")["status"], "unavailable")

    @staticmethod
    def amap_response(url, params, **_kwargs):
        if url.endswith("/place/text"):
            results = {
                "西湖": [poi("西湖", "120.150000,30.250000"), poi("西湖", "114.4,23.09", "惠州市")],
                "杭州东站": [poi("杭州东站", "120.210000,30.290000")],
                "断桥": [poi("断桥", "120.160000,30.260000")],
            }
            return {"status": "1", "pois": results[params["keywords"]]}, TIME
        if url.endswith("/place/around"):
            return {"status": "1", "pois": [poi("东站充电站", "120.211,30.29"), poi("无定位", [])]}, TIME
        if url.endswith("/direction/driving"):
            return {"status": "1", "route": {"paths": [{
                "distance": "4800", "cost": {"duration": "650"}, "steps": [
                    {"polyline": "120.15,30.25;120.16,30.26"}, {"polyline": "120.16,30.26;120.21,30.29"},
                ],
            }]}}, TIME
        raise AssertionError(f"Unexpected upstream path {urlsplit(url).path}")


class AmapUriTests(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"CABINPILOT_MAP_PROVIDER": "amap_uri", "CABINPILOT_AMAP_KEY": ""})
        env.start()
        self.addCleanup(env.stop)
        self.enterContext(patch.object(providers, "fetch", side_effect=AssertionError("A URI requires no upstream call")))
        self.client = self.enterContext(TestClient(create_app("demo")))

    def check_link(self, result, keyword):
        self.assertEqual(result["status"], "handoff")
        self.assertTrue(result["success"])
        self.assertEqual(result["source"]["name"], "高德地图")
        url = urlsplit(result["data"]["map_url"])
        self.assertEqual((url.scheme, url.netloc, url.path), ("https", "uri.amap.com", "/search"))
        self.assertEqual(parse_qs(url.query), {"keyword": [keyword], "src": ["CabinPilot"], "callnative": ["1"]})
        self.assertNotIn("distance_m", result["data"])
        self.assertNotIn("duration_s", result["data"])

    def test_route_handoff_preserves_origin_and_waypoints(self):
        args = {"origin": "杭州西湖", "destination": "杭州东站", "waypoints": ["断桥"]}
        result = self.client.post("/api/services", json={"service": "plan_route", "args": args}).json()
        self.check_link(result, "杭州东站")
        self.assertEqual(result["data"]["requested_route"], args)
        self.assertIn("杭州西湖", result["message"])
        self.assertIn("断桥", result["message"])

    def test_legacy_amap_settings_still_use_keyless_official_search(self):
        with patch.dict(os.environ, {"CABINPILOT_MAP_PROVIDER": "amap", "CABINPILOT_AMAP_KEY": TEST_KEY}):
            result = self.client.post("/api/services", json={
                "service": "search_places", "args": {"near": "杭州东站", "category": "charging_station"},
            })
        self.assertNotIn(TEST_KEY, result.text)
        self.check_link(result.json(), "杭州东站 充电站")

    def test_demo_chat_generates_a_link_from_the_destination(self):
        response = self.client.post("/api/chat", json={"message": "导航去杭州东站。"}).json()
        self.check_link(response["service_results"][0], "杭州东站")
        self.assertIn("杭州东站", response["reply"])
        blocked = self.client.post("/api/chat", json={"message": "不要导航去杭州东站。"}).json()
        self.assertFalse(blocked.get("service_results"))
