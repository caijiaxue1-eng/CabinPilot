"""Check adapter scoring, isolation and calibration/report entry points."""
import csv
import json
import sys
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.agent import graph
from app.agent.comfort import COMFORT_HINT
from app.agent.embedding_shadow import EmbeddingShadow
from app.agent.semantic import _PROTOTYPES
from scripts.evaluate_embedding import main
from test_intent_funnel import ScriptedModel, isolated_cabin, make_agent, turn


def fake_encoder(texts):
    if len(texts) > 1:
        return [[1, 0], *[[0, 1]] * (len(texts) - 1)]
    return [[1, 0]]


def test_cosine_and_prototype_aggregation():
    shadow = EmbeddingShadow(fake_encoder, model_id="fixture")
    prediction = shadow.score("任意测试文本")
    assert prediction["label"] == "cooler"
    assert prediction["scores"]["other"] == 0
    assert prediction["margin"] == 1


def test_shadow_records_hypothesis_without_changing_actions(isolated_cabin):
    shadow = EmbeddingShadow(fake_encoder, model_id="fixture")
    model = ScriptedModel(AIMessage(content="我想了解更多。"))
    agent, _ = make_agent(model, embedding_shadow=shadow)
    before = isolated_cabin.get_state()

    state, trace = turn(agent, "刚坐进来没多久，膝盖和手背都冰透了。")
    observation = trace.local_semantic["embedding_shadow"]
    assert observation["label"] == "cooler"
    assert observation["hypothetical_action"] == {"name": "set_climate", "args": {"temperature_c": 25.0}}
    assert trace.model_requests == 1 and not state["pending_action"]
    assert not trace.tool_calls and isolated_cabin.get_state() == before

    _, trace = turn(agent, "把挡风玻璃的除霜功能开启一下。")
    assert trace.local_semantic is None
    assert isolated_cabin.get_state()["front_defrost"] is True


def test_shadow_score_error_preserves_the_baseline_route(isolated_cabin):
    def broken_encoder(texts):
        return fake_encoder(texts) if len(texts) > 1 else [[0, 0]]

    model = ScriptedModel(AIMessage(content="我想了解更多。"))
    agent, _ = make_agent(model, embedding_shadow=EmbeddingShadow(broken_encoder, model_id="fixture"))
    _, trace = turn(agent, "刚坐进来没多久，膝盖和手背都冰透了。")
    assert trace.local_semantic["embedding_shadow"] == {"status": "error", "reason": "ValueError"}
    assert trace.model_requests == 1 and not trace.tool_calls


def test_hybrid_candidates_reach_model_and_wait_for_confirmation(monkeypatch, isolated_cabin):
    text = "风扇的风吹得太猛了"

    def score(_):
        return {"scores": {label: .9 if label == "less_fan" else .3 for label in _PROTOTYPES}}

    monkeypatch.setenv("CABINPILOT_BGE_DIR", "models/bge-small-zh-v1.5")
    monkeypatch.setattr(graph, "load_embedding_shadow", lambda _: SimpleNamespace(score=score))
    model = ScriptedModel(
        AIMessage(content="明白，我先维持当前设置。"),
        AIMessage(content="", tool_calls=[{
            "name": COMFORT_HINT, "args": {"need": "less_fan", "evidence": text}, "id": "hint",
        }]),
    )
    agent, _ = make_agent(model)

    declined, trace = turn(agent, text, thread="declined")
    assert trace.model_requests == 1 and not declined["pending_action"]
    assert not trace.tool_calls and isolated_cabin.get_state()["fan_speed"] == 2

    state, trace = turn(agent, text)
    assert trace.model_requests == 1 and trace.local_semantic["accepted"]
    assert trace.model_fallback_reason == "fused_candidates_for_model"
    assert trace.local_semantic["fusion"]["candidates"][0] == "less_fan"
    assert "本轮本地语义候选" in model.requests[0][1][0].content
    assert state["pending_action"]["action"] == {"name": "set_fan_speed", "args": {"level": 1}}
    assert state["messages"][-1].response_metadata["comfort_hint"]["accepted"]
    assert isolated_cabin.get_state()["fan_speed"] == 2
    _, confirmed = turn(agent, "嗯呢")
    assert confirmed.model_requests == 0 and isolated_cabin.get_state()["fan_speed"] == 1


@pytest.mark.parametrize("paired,hybrid", [(False, False), (True, False), (True, True)])
def test_embedding_cli_exports_calibration_and_comparable_reports(tmp_path, monkeypatch, paired, hybrid):
    from scripts import evaluate_embedding

    output = tmp_path / "report"
    model = EmbeddingShadow(fake_encoder, model_id="fixture", fingerprint="test-fingerprint")
    monkeypatch.setattr(evaluate_embedding, "load_embedding_shadow", lambda _: model)
    mode = ["--model-dir", str(tmp_path)] if paired else ["--baseline-only"]
    monkeypatch.setattr(sys, "argv", ["embedding", *mode, *(["--hybrid"] if hybrid else []), "--output-dir", str(output)])
    main()
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    expected = {"tfidf"} | ({"embedding"} if paired else set()) | ({"hybrid"} if hybrid else set())
    assert set(report["backends"]) == expected
    for name, backend in report["backends"].items():
        if name != "hybrid":
            assert backend["fit_temperature"]["fit_samples"] == 60
        assert backend["classification"]["samples"] == 80
    with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 200 * len(expected)
    assert {row["split"] for row in rows} == {"prob_calibration", "route_calibration", "test_candidate"}
    assert (output / "risk_coverage.csv").is_file()
