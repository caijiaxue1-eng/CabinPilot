from fastapi.testclient import TestClient
from app.web_api.main import create_app


def test_demo_smoke():
    client = TestClient(create_app("demo"))
    assert client.get("/api/health").json()["mode"] == "demo"
    assert client.get("/api/vehicle/state").json()["state"]["speed_kmh"] == 60
    r = client.patch("/api/vehicle/state", json={"field": "speed_kmh", "value": 100})
    assert r.json()["ok"]
    deny = client.patch("/api/vehicle/state", json={"field": "windows_open", "value": True}).json()
    assert deny["ok"] is False
    assert deny["state"]["windows_open"] is False
    client.patch("/api/vehicle/state", json={"field": "speed_kmh", "value": 60})
    result = client.post("/api/chat", json={"message": "只把风量调到2档，其他功能不要改变。"}).json()
    assert result["state"]["fan_speed"] == 2
    assert result["state"]["windows_open"] is False
    assert client.patch("/api/vehicle/state", json={"field": "fan_speed", "value": 9}).status_code == 422
    assert client.patch("/api/vehicle/state", json={"field": "windows_open", "value": 1}).status_code == 422


def test_demo_colloquial_confirmation_is_scoped_to_its_thread():
    with TestClient(create_app("demo")) as client:
        def chat(message, thread):
            return client.post("/api/chat", json={"message": message, "thread_id": thread}).json()

        first = chat("前挡玻璃起雾了", "proposal")
        assert "打开前挡风除雾吗" in first["reply"] and not first["state"]["front_defrost"]
        assert not chat("嗯呢", "another-thread")["state"]["front_defrost"]
        assert chat("嗯呢", "proposal")["state"]["front_defrost"]


def test_state_shared_between_chat_and_manual():
    client = TestClient(create_app("demo"))
    client.patch("/api/vehicle/state", json={"field": "fan_speed", "value": 4})
    r = client.post("/api/chat", json={"message": "把风量调到3档，切换到内循环。"}).json()
    assert r["state"]["fan_speed"] == 3
    assert r["state"]["circulation_mode"] == "inner"
    assert client.get("/api/vehicle/state").json()["state"]["fan_speed"] == 3
    assert len(client.get("/api/events").json()["events"]) >= 3


def test_demo_memory_is_explicitly_fake():
    client = TestClient(create_app("demo"))
    client.post("/api/chat", json={"message": "请记住，我习惯空调24度"})
    pref = client.get("/api/memory/demo-user").json()["preference"]
    assert pref["temperature_c"] == 24
    assert "演示" in pref["source"]


def test_configured_default_user_is_shared_with_memory_page(monkeypatch):
    monkeypatch.setenv("CABINPILOT_USER_ID", "configured-user")
    client = TestClient(create_app("demo"))
    assert client.get("/api/health").json()["user_id"] == "configured-user"
    client.post("/api/chat", json={"message": "请记住，我习惯空调24度，风量三档"})
    memory = client.get("/api/memory/configured-user").json()["preference"]
    assert memory["temperature_c"] == 24 and memory["fan_speed"] == 3
    assert client.get("/api/memory/demo-user").json()["preference"] is None


def test_real_memory_filters_invalid_store_data(monkeypatch):
    from langgraph.store.memory import InMemoryStore
    from app.memory.service import CLIMATE_PREFERENCE_KEY, climate_preference_namespace
    from app.memory import store as store_module

    store = InMemoryStore()
    store.put(climate_preference_namespace("broken"), CLIMATE_PREFERENCE_KEY, {"temperature_c": "100"})
    monkeypatch.setattr(store_module, "get_memory_store", lambda: store)
    with TestClient(create_app("real")) as client:
        assert client.get("/api/memory/broken").json()["preference"] is None


def test_real_web_accepts_manual_control_and_status_during_model_wait(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from app.simulator.vehicle_simulator import vehicle_simulator

    app = create_app("real")
    service = app.state.service
    started, release = Event(), Event()

    def delayed_chat(message, user_id, thread_id):
        started.set()
        if not release.wait(5):
            raise TimeoutError("test did not release the simulated model")
        return {"reply": "完成", "state": service.state(), "trace": [], "memory_used": None}

    monkeypatch.setattr(service.engine, "chat", delayed_chat)
    prior = vehicle_simulator.get_state()
    try:
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as workers:
            chat = workers.submit(client.post, "/api/chat", json={"message": "查询车况"})
            try:
                assert started.wait(2)
                patch = workers.submit(client.patch, "/api/vehicle/state", json={"field": "speed_kmh", "value": 100})
                assert patch.result(timeout=2).json()["state"]["speed_kmh"] == 100
                status = workers.submit(client.get, "/api/vehicle/state")
                assert status.result(timeout=2).json()["state"]["speed_kmh"] == 100
            finally:
                release.set()
            assert chat.result(timeout=2).status_code == 200
    finally:
        vehicle_simulator.reset(prior)


def test_evaluation_endpoint_lists_coverage_and_legacy_reports(tmp_path, monkeypatch):
    import json
    from app.web_api import main

    reports = tmp_path / "evaluation_reports"
    coverage = reports / "coverage" / "semantic_test"
    final = reports / "final_eval" / "latest" / "main_active"
    coverage.mkdir(parents=True)
    final.mkdir(parents=True)
    (reports / "eval_v2_old.json").write_text(json.dumps({"summary": {"total_trials": 60}}), encoding="utf-8")
    (coverage / "summary.json").write_text(json.dumps({"total": 24, "pass": 22}), encoding="utf-8")
    (final / "summary.json").write_text(json.dumps({"total": 63, "pass": 62}), encoding="utf-8")

    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    result = TestClient(create_app("demo")).get("/api/evaluation/summary").json()
    entries = {row["name"]: row for row in result["reports"]}
    assert entries["coverage/semantic_test"]["summary"]["total"] == 24
    assert entries["final_eval/latest/main_active"]["summary"]["pass"] == 62
    assert entries["eval_v2_old.json"]["kind"] == "vehicle"
    assert entries["eval_v2_old.json"]["summary"]["total_trials"] == 60
