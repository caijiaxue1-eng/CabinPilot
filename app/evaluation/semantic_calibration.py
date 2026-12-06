"""Offline evaluation of current TF-IDF; calibration artifacts are not runtime policy."""
from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.agent.dialogue import begin_dialogue
from app.agent.policy import comfort_proposal
from app.agent.router import route_turn
from app.agent.semantic import diagnose, MIN_MARGIN
from app.evaluation.calibration_data import DATA, ROOT, LABELS, digest
from app.evaluation.metrics import (
    accepts_threshold, class_metrics, choose_threshold, conformal_metrics, conformal_quantile,
    distribution, fit_temperature, forced_choice_aurc, probability_metrics, risk_curve, selective_metrics,
)
from app.evaluation.scenario_schema import _StateValueContract
from app.evaluation.report import percentile
from scripts.run_eval_research import project_hash


def predict(example):
    started = time.perf_counter()
    diagnostic = diagnose(example.text)
    elapsed = time.perf_counter() - started
    prediction = diagnostic["prediction"]
    state = _StateValueContract().model_dump()
    context = begin_dialogue({"messages": [HumanMessage(content=example.text)]}, user="evaluation",
                             now=0, timeout=300, reference=state, preferences={})
    # Exactly the current local router; it never contacts the model or executes a tool.
    result = route_turn(context, mode="active", disabled_rules=set(), enable_services=True,
                        semantic_followup=True, semantic_mode="active")
    plan = result["intent"]
    reached = bool(plan.get("semantic"))
    possible = bool(prediction.label != "other" and comfort_proposal(
        prediction.label, user="evaluation", reference=state, temperature=None))
    eligible = bool(reached and diagnostic["evidence_ok"] and diagnostic["statement_ok"]
                    and prediction.margin >= MIN_MARGIN and possible)
    return {
        **example.model_dump(), "prediction": prediction.label, "score": prediction.score,
        "margin": prediction.margin, "scores": diagnostic["scores"], "evidence_ok": diagnostic["evidence_ok"],
        "statement_ok": diagnostic["statement_ok"], "reached_semantic": reached, "route_eligible": eligible,
        "runtime_applied": bool(plan.get("semantic", {}).get("applied")), "router_layer": plan["layer"],
        "router_decision": plan["decision"], "latency_seconds": elapsed,
    }


def evaluate_semantic(examples, output: Path, *, risk_budget=.05, min_accepted=10, alpha=.1,
                      test_status="not_evaluated", data_sha256=None):
    rows = [predict(example) for example in examples]
    fitted = fit_temperature([r for r in rows if r["split"] == "prob_calibration"])
    for row in rows:
        row["raw_softmax"] = distribution(row["scores"])
        row["probabilities"] = distribution(row["scores"], fitted["temperature"])
        row["confidence"] = max(row["probabilities"].values())
        row["correct"] = row["prediction"] == row["label"]
    route_rows = [r for r in rows if r["split"] == "route_calibration"]
    threshold = choose_threshold(route_rows, risk_budget, min_accepted)
    q = conformal_quantile(route_rows, alpha)
    for row in rows:
        row["calibrated_accepted"] = accepts_threshold(row, threshold["threshold"])
        row["conformal_set"] = [label for label in LABELS if 1-row["probabilities"][label] <= q+1e-12]
    split_results = {}
    curves, reliability_rows = [], []
    for split in dict.fromkeys(row["split"] for row in rows):
        group = [r for r in rows if r["split"] == split]
        raw_prob = probability_metrics(group, "raw_softmax")
        calibrated = probability_metrics(group, "probabilities")
        for kind, metrics in (("raw_softmax", raw_prob), ("calibrated", calibrated)):
            reliability_rows.extend({"split": split, "kind": kind, **b} for b in metrics["reliability"])
        reached = [r for r in group if r["reached_semantic"]]
        report = {
            "class_metrics": class_metrics(group),
            "forced_choice_aurc": forced_choice_aurc(group),
            "reached_semantic_class_metrics": class_metrics(reached),
            "raw_softmax_probability_metrics": raw_prob, "calibrated_probability_metrics": calibrated,
            "runtime_gate": selective_metrics(group, lambda r: r["runtime_applied"]),
            "experimental_gate": selective_metrics(group, lambda r: r["calibrated_accepted"]),
            "conformal": conformal_metrics(group, q),
            "latency_seconds_p50": percentile(sorted(r["latency_seconds"] for r in group), .5),
            "latency_seconds_p95": percentile(sorted(r["latency_seconds"] for r in group), .95),
            "tags": dict(Counter(t for r in group for t in r["tags"].split(","))),
            "by_gold_risk": {},
        }
        for risk in sorted(set(r["risk"] for r in group)):
            risk_rows = [r for r in group if r["risk"] == risk]
            report["by_gold_risk"][risk] = selective_metrics(risk_rows, lambda r: r["calibrated_accepted"])
        ood = [r for r in group if "business_ood" in r["tags"].split(",")]
        report["business_ood_subset"] = {"samples": len(ood),
            "incorrect_comfort_accepts_runtime": sum(r["runtime_applied"] for r in ood),
            "incorrect_comfort_accepts_experimental": sum(r["calibrated_accepted"] for r in ood)}
        split_results[split] = report
        curves.extend({"split": split, **point} for point in risk_curve(group))
    metadata = {
        "backend": "tfidf_character_ngrams", "test_status": test_status,
        "data_sha256": data_sha256 or {"bundled_semantic.tsv": digest(DATA / "semantic.tsv")},
        "semantic_code_sha256": digest(ROOT / "app/agent/semantic.py"),
        "project_code_sha256": project_hash(),
        "protocol": "annotated_calibration", "reference_state": _StateValueContract().model_dump(),
        "semantic_scope": "five implicit comfort labels plus non-comfort other",
        "calibration": fitted, "route_threshold": threshold, "conformal": {"alpha": alpha, "q": q},
        "warnings": [
            "This is an offline, synthetic single-turn benchmark; other means outside comfort scope, not necessarily business OOD.",
            "Softmax transforms similarity scores, not model logits. Temperature is estimated on prob_calibration only.",
            "Threshold is chosen on route_calibration by empirical accepted error. Wilson interval is descriptive, not a guarantee.",
            "No calibration artifact changes production policy. Conformal sets have no safety authorization and no guaranteed conditional coverage.",
            "Bundled test_candidate examples are visible draft data authored in the development conversation, not independently blind.",
            "AURC uses forced choices over all items. The separate risk-coverage curve preserves runtime eligibility; it can terminate before full coverage.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    def write(name, value):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write("calibration.json", metadata)
    summary = {**metadata, "splits": split_results}
    write("summary.json", summary)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    def csv_rows(name, records):
        if not records:
            return
        with (output / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            for row in records:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                                 for k, v in row.items()})
    csv_rows("predictions.csv", rows)
    csv_rows("risk_coverage.csv", curves)
    csv_rows("reliability.csv", reliability_rows)
    return summary
