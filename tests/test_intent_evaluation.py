"""Regression tests for the expanded offline taxonomy."""
import json

from app.agent.embedding_shadow import EmbeddingShadow
from app.agent.semantic import diagnose
from app.evaluation.intent_suite import (
    LABELS, PROTOTYPES, REFERENCE, Compound, _compound_report, _gate_reason, evaluate, load_data, shadow_action,
)
from app.simulator.cabin import cabin_simulator


def test_new_proposal_targets_respect_the_simulated_state():
    state = cabin_simulator.get_state()
    assert shadow_action("more_fan", REFERENCE) == {"name": "set_fan_speed", "args": {"level": 3}}
    assert shadow_action("more_fan", {**REFERENCE, "fan_speed": 5}) is None
    assert shadow_action("isolate_outside_air", REFERENCE) == {
        "name": "set_air_circulation", "args": {"mode": "inner"},
    }
    assert shadow_action("isolate_outside_air", {**REFERENCE, "windows_open": True}) == {
        "name": "set_windows", "args": {"is_open": False},
    }
    assert shadow_action("isolate_outside_air", {**REFERENCE, "circulation_mode": "inner"}) is None
    assert cabin_simulator.get_state() == state
    assert set(diagnose("风很小")["scores"]) == set(LABELS) - {"more_fan", "isolate_outside_air"}


def test_shadow_screen_distinguishes_the_rear_window_from_the_front():
    assert _gate_reason("后挡玻璃上冒了一层水雾。") == "rear_defog_unsupported"
    assert _gate_reason("这两句都是我替别人转述的。") == "reported_speech"
    assert _gate_reason("前挡玻璃上冒了一层水雾。") is None


def test_compound_keeps_candidates_and_defers_conflicting_actions():
    def score(text):
        label = "fresh_air" if "不透气" in text else "isolate_outside_air"
        return {"label": label, "scores": {key: float(key == label) for key in LABELS}, "margin": 1}

    examples = [Compound(id="conflict", text="车里不透气，烟味往里飘。",
                         labels=["fresh_air", "isolate_outside_air"])]
    metrics, (record,) = _compound_report(examples, score, .1, .5)
    assert metrics["raw_comfort_exact"] == 1
    assert record["raw_candidates"] == ["fresh_air", "isolate_outside_air"]
    assert record["gated_candidates"] == []
    assert record["gate_reason"] == "conflicting_candidate_needs"


def test_extended_paired_report_with_fixture_embeddings(tmp_path):
    def encoder(texts):
        return [[1, 0], *[[0, 1]] * (len(texts) - 1)]

    rows, compounds, hashes = load_data()
    model = EmbeddingShadow(encoder, model_id="fixture", prototypes=PROTOTYPES)
    assert tuple(model.score("风量太小")["scores"]) == LABELS
    output = tmp_path / "report"
    evaluate(rows, compounds, hashes, embedding=model, output=output)
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert report["control"] == "offline_shadow_only"
    assert report["single_test_samples"] == 119
    assert set(report["backends"]) == {"tfidf", "embedding"}
    for backend in report["backends"].values():
        assert backend["fit_temperature"]["fit_samples"] == 80
        assert backend["classification"]["per_class"]["more_fan"]["support"] == 12
        assert backend["compounds"]["samples"] == 17
        assert backend["non_comfort_breakdown"]["unsupported"]["samples"] > 0
    assert (output / "compound_predictions.csv").is_file()
