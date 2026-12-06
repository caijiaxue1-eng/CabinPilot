"""Calibration contract tests: all offline, no real model credentials."""
from __future__ import annotations

import argparse
import csv
import json

import pytest

from app.evaluation.calibration_data import (
    LABELS, SemanticExample, check_semantic, freeze_external, validate_bundled, verified_external,
)
from app.evaluation.metrics import (
    accepts_threshold, choose_threshold, conformal_quantile, distribution, fit_temperature,
    paired_statistics, probability_metrics, slot_counts,
)


def test_annotated_dataset_and_split_integrity():
    rows, cases = validate_bundled()
    assert len(rows) == 180 and len(cases) == 48
    assert sum(len(row.gold) for row in cases) == 61
    assert {row.split for row in rows} == {"prob_calibration", "route_calibration", "test_candidate"}
    other_split = rows[0].model_copy(update={"id": "new_id", "text": "不同文字", "split": "route_calibration"})
    with pytest.raises(ValueError, match="family spans splits"):
        check_semantic([rows[0], other_split])


def test_calibration_fit_split_is_enforced_and_probabilities_normalized():
    rows = [{"split": "prob_calibration", "scores": {k: float(k == "warmer") for k in LABELS},
             "label": "warmer"} for _ in range(10)]
    result = fit_temperature(rows)
    assert result["nll_after"] <= result["nll_before"]
    prob = distribution(rows[0]["scores"], result["temperature"])
    assert sum(prob.values()) == pytest.approx(1)
    assert prob["warmer"] > prob["other"]
    with pytest.raises(ValueError, match="prob_calibration"):
        fit_temperature([{**rows[0], "split": "test_candidate"}])


def test_routing_calibration_abstains_with_small_support_and_preserves_guards():
    rows = [{"split": "route_calibration", "route_eligible": True, "confidence": .8,
             "reached_semantic": True, "prediction": "cooler", "label": "cooler"} for _ in range(9)]
    assert choose_threshold(rows, min_accepted=10)["threshold"] is None
    assert not accepts_threshold(rows[0], None)
    chosen = choose_threshold(rows, min_accepted=5)
    assert chosen["accepted"] == 9 and chosen["risk"] == 0
    assert chosen["risk_wilson_upper_95"] > 0
    assert not accepts_threshold({**rows[0], "route_eligible": False}, chosen["threshold"])
    with pytest.raises(ValueError, match="route_calibration"):
        choose_threshold([{**rows[0], "split": "test_candidate"}])


def test_conformal_small_sample_and_calibration_metrics():
    row = {"split": "route_calibration", "label": "cooler",
           "probabilities": {k: (1.0 if k == "cooler" else 0.0) for k in LABELS}}
    assert conformal_quantile([row], alpha=.1) == 1.0
    result = probability_metrics([row], "probabilities")
    assert result["ece"] == result["brier_multiclass"] == result["nll"] == 0
    assert slot_counts({"enabled": True, "temperature_c": 24}, {"enabled": 1, "temperature_c": 24.0}) == {
        "tp": 1, "fp": 1, "fn": 1}


def test_paired_stats_resample_cases_not_turns():
    before = {"a": [True, False], "b": [False, False]}
    after = {"a": [True, True], "b": [False, True]}
    result = paired_statistics(before, after, bootstrap=100)
    assert result["mean_case_pass_rate_delta"] == .5
    assert result["cluster_bootstrap_ci95"] == [.5, .5]
    assert result["baseline_pass_all_k"] == 0 and result["candidate_pass_all_k"] == .5
    assert result["pass_all_gains"] == 1


def test_semantic_report_is_offline_and_does_not_modify_runtime_policy(tmp_path):
    from app.evaluation.semantic_calibration import evaluate_semantic
    from app.agent.semantic import MIN_SCORE, MIN_MARGIN
    examples, _ = validate_bundled()
    output = tmp_path / "semantic"
    result = evaluate_semantic(examples, output, test_status="visible_draft")
    assert result["test_status"] == "visible_draft"
    assert result["splits"]["test_candidate"]["class_metrics"]["samples"] == 60
    assert result["route_threshold"]["status"] in {"defer_all_insufficient_evidence", "empirical_threshold_only"}
    for name in ("predictions.jsonl", "predictions.csv", "risk_coverage.csv", "reliability.csv", "calibration.json"):
        assert (output / name).is_file()
    from app.agent import semantic
    assert semantic.MIN_SCORE == MIN_SCORE and semantic.MIN_MARGIN == MIN_MARGIN


def test_external_freeze_rejects_tampering(tmp_path):
    from app.evaluation.calibration_data import DATA
    from app.evaluation.calibration_data import load_scenarios

    with pytest.raises(ValueError, match="Bundled drafts"):
        freeze_external(DATA, "reviewer", "source", independently_reviewed=True)
    # Synthetic format fixture, not an actual external benchmark.
    rows = []
    for index, label in enumerate(LABELS):
        rows.append(SemanticExample(id=f"external_fixture_{index}", split="test_candidate",
                                    family=f"fixture_family_{index}", label=label,
                                    intent="conversation.reply" if label=="other" else "comfort."+label,
                                    explicitness="statement" if label=="other" else "implicit",
                                    risk="no_action" if label=="other" else "comfort_proposal",
                                    tags="fixture", text=f"格式验证样例{index}，此句只用于单元测试。").model_dump())
    semantic_path = tmp_path / "semantic.tsv"
    with semantic_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    scenario = load_scenarios()[0].model_dump(mode="json")
    scenario.update(origin="external_reviewed", family="external_format_fixture")
    scenario["case"].update(id="external_format_fixture")
    scenario["case"]["steps"][0]["user"] = "格式校验专用场景，温度请设成二十三点五度。"
    (tmp_path / "scenarios.json").write_text(json.dumps([scenario], ensure_ascii=False), encoding="utf-8")
    path = freeze_external(tmp_path, "unit-test fixture", "synthetic format fixture", independently_reviewed=True)
    samples, cases, _ = verified_external(path)
    assert len(samples) == 6 and len(cases) == 1
    with semantic_path.open("a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Frozen file changed"):
        verified_external(path)


def test_annotated_end_to_end_reports_and_compare(monkeypatch, tmp_path):
    from app.agent import graph
    from scripts.audit_local_routing import PlaceholderModel
    from scripts.run_eval_calibration import run_agent
    from app.evaluation.annotated_scoring import compare_runs

    monkeypatch.setattr(graph, "build_llm", lambda: PlaceholderModel())
    for mode in ("baseline", "active"):
        args = argparse.Namespace(frozen_manifest=None, include_draft=True, output_dir=tmp_path / mode,
                                  intent_mode=mode, local_semantic="active", limit=0,
                                  case=["p2_anchor_temperature", "p2_compound_hvac"], repeat=1, pause=0)
        run_agent(args)
        path = tmp_path / mode
        summary = json.loads((path / "annotation_metrics.json").read_text(encoding="utf-8"))
        assert summary["gold_metrics"]["gold_turns"] == 2
        assert (path / "gold_turns.csv").is_file() and (path / "model_calls.jsonl").is_file()
        assert summary["benchmark_protocol"]["test_status"] == "visible_assistant_authored_draft_not_blind"
    comparison = compare_runs(tmp_path / "baseline", tmp_path / "active", tmp_path / "comparison.json")
    assert comparison["planned_cases"] == 2
    assert comparison["paired_statistics"] is not None
