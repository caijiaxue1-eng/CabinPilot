"""Regression checks for Retrieval screening, reranking and replay."""
import json

import pytest

from app.evaluation import intent_suite, retrieval_suite
from app.evaluation.request_screen import fan_direction, screen_reason


@pytest.mark.parametrize(("text", "reason"), [
    ("清掉之前存的座舱风量记录。", "memory_request"),
    ("空调风是挺猛的，你不用给我调。", "negation_or_keep"),
    ("我听同事提到车里送风太小，帮我润色这句话。", "reported_or_quoted"),
    ("风口出风太没劲，衣服边都吹不动。", None),
])
def test_screen_matches_requests_without_confusing_physical_negation(text, reason):
    assert screen_reason(text) == reason


@pytest.mark.parametrize(("text", "direction"), [
    ("我们坐在头排，前面风扇吹过来的风压真低。", "more_fan"),
    ("送来的风太有劲，领口一直被掀起来。", "less_fan"),
    ("风量太小，不过靠窗的出风太猛。", None),
    ("风口位置很低。", None),
    ("之前出风太弱，现在好多了。", None),
    ("出风太小，风量不用调。", None),
])
def test_direction_requires_matching_device_evidence(text, direction):
    assert fan_direction(text)[0] == direction


def test_reranking_changes_direction_without_raising_top_score():
    scores = dict.fromkeys(intent_suite.LABELS, 0.2)
    scores.update(less_fan=.9, more_fan=.7)
    base = {"text": "这里的送风太弱了。", "prediction": "less_fan", "scores": scores,
            "gate_reason": None, "reached_semantic": True, "margin": .2}
    result = retrieval_suite._variant_row(base, apply_screen=True, apply_direction=True)
    assert result["prediction"] == "more_fan"
    assert result["candidate_action"] == {"name": "set_fan_speed", "args": {"level": 3}}
    assert max(result["scores"].values()) == max(scores.values())
    assert scores["less_fan"] == .9
    scores["other"] = 1
    base["prediction"] = "other"
    result = retrieval_suite._variant_row(base, apply_screen=True, apply_direction=True)
    assert result["prediction"] == "other" and not result["route_eligible"]


def test_intent_replay_matches_baseline_and_only_reports_old_cohort(tmp_path):
    source = tmp_path / "intent"
    legacy, compounds, hashes = intent_suite.load_data()
    original = intent_suite.evaluate(legacy, compounds, hashes, embedding=None, output=source)
    legacy, challenge, verified_hashes, challenge_hash = retrieval_suite.load_data()
    output = tmp_path / "retrieval"
    retrieval_suite.evaluate(legacy, challenge, verified_hashes, challenge_hash, embedding=None, replay=source,
                    output=output, budget=.05, min_accepted=10)
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    variants = report["backends"]["tfidf"]
    baseline = variants["raw_baseline"]["tests"]["reference_set"]
    assert report["mode"] == "reference_score_replay"
    assert report["challenge_sha256"] is None
    assert baseline["classification"] == original["backends"]["tfidf"]["classification"]
    assert baseline["proposal_gate"] == original["backends"]["tfidf"]["proposal_gate"]
    assert set(variants) == {name for name, _, _ in retrieval_suite.VARIANTS}
    assert all(set(variant["tests"]) == {"reference_set"} for variant in variants.values())
