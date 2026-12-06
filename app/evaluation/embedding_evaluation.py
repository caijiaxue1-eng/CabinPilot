"""Paired shadow scoring with disjoint calibration and test data."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from langchain_core.messages import HumanMessage

from app.agent.dialogue import begin_dialogue
from app.agent.policy import comfort_proposal
from app.agent.router import route_turn
from app.agent.semantic import diagnose, fuse_scores
from app.evaluation.metrics import (
    accepts_threshold, class_metrics, distribution, fit_temperature, risk_curve, selective_metrics,
)
from app.evaluation.report import percentile
from app.evaluation.scenario_schema import _StateValueContract
from scripts.run_eval_research import read_rows, write_json


def _action(label, reference):
    proposed = comfort_proposal(label, user="evaluation", reference=reference, temperature=None)
    return proposed[0]["action"] if proposed else None


def _score_pair(example, embedding, *, hybrid=False):
    reference = _StateValueContract().model_dump()
    turn = begin_dialogue({"messages": [HumanMessage(content=example.text)]}, user="evaluation",
                          now=0, timeout=300, reference=reference, preferences={})
    plan = route_turn(turn, mode="active", disabled_rules=set(), enable_services=True,
                      semantic_followup=True, semantic_mode="active")["intent"]
    operational = plan.get("semantic") or {}
    started = perf_counter()
    tfidf = diagnose(example.text)
    baseline = {
        "label": tfidf["prediction"].label, "margin": tfidf["prediction"].margin, "scores": tfidf["scores"],
        "latency_seconds": perf_counter() - started,
    }
    common = {**example.model_dump(), "reached_semantic": bool(operational),
              "gold_action": _action(example.label, reference)}

    def record(name, observation, *, runtime_applied=None):
        action = _action(observation["label"], reference)
        return {
            **common, "backend": name, "prediction": observation["label"], "scores": observation["scores"],
            "margin": observation["margin"], "latency_seconds": observation["latency_seconds"],
            "runtime_applied": runtime_applied, "candidate_action": action,
            "route_eligible": bool(operational and action and observation["margin"] > 0),
        }

    result = [record("tfidf", baseline, runtime_applied=bool(operational.get("applied")))]
    if embedding is not None:
        encoded = embedding.score(example.text)
        result.append(record("embedding", encoded))
        if hybrid:
            started = perf_counter()
            scores = fuse_scores(baseline["scores"], encoded["scores"])
            first, second, *_ = sorted(scores, key=scores.__getitem__, reverse=True)
            result.append(record("hybrid", {
                "label": first,
                "scores": scores,
                "margin": scores[first] - scores[second],
                "latency_seconds": baseline["latency_seconds"] + encoded["latency_seconds"] + perf_counter() - started,
            }))
    return result


def _threshold(calibration, budget, min_accepted):
    valid = [point for point in risk_curve(calibration) if point["accepted"] >= min_accepted
             and point["risk"] <= budget and not point["accepted_non_comfort"]]
    if not valid:
        return {"threshold": None, "status": "defer_all_insufficient_evidence"}
    point = max(valid, key=lambda p: (p["accepted"], -p["risk"], p["threshold"]))
    return {**point, "status": "empirical_threshold_only"}


def _measure(rows, select):
    return {
        **selective_metrics(rows, select),
        "correct_accepted_hypothetical_actions": sum(
            select(row) and row["candidate_action"] == row["gold_action"] for row in rows
        ),
    }


def _evaluate_backend(rows, budget, min_accepted):
    hybrid = rows[0]["backend"] == "hybrid"
    temperature = None if hybrid else fit_temperature([row for row in rows if row["split"] == "prob_calibration"])
    for row in rows:
        scores = row["scores"] if hybrid else distribution(row["scores"], temperature["temperature"])
        row["confidence"] = max(scores.values())
    threshold = _threshold([row for row in rows if row["split"] == "route_calibration"], budget, min_accepted)
    for row in rows:
        row["calibration_gate_accepts"] = accepts_threshold(row, threshold["threshold"])
    test = [row for row in rows if row["split"] == "test_candidate"]
    actual = None
    if test[0]["backend"] == "tfidf":
        actual = _measure(test, lambda row: row["runtime_applied"])
    return {
        "classification": class_metrics(test),
        "proposal_gate": _measure(test, lambda row: row["calibration_gate_accepts"]),
        "active_tfidf_gate": actual,
        "fit_temperature": temperature,
        "route_threshold": threshold,
        "scoring_latency_p95_seconds": percentile(sorted(row["latency_seconds"] for row in test), .95),
    }, risk_curve(test)


def _csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def evaluate_shadow(examples, *, embedding, output: Path, sources, risk_budget=.05, min_accepted=10, hybrid=False):
    """Use the same prototypes and semantic-entry conditions for both score distributions."""
    scored = [row for example in examples for row in _score_pair(example, embedding, hybrid=hybrid)]
    backends, curve_rows = {}, []
    for name in dict.fromkeys(row["backend"] for row in scored):
        backends[name], points = _evaluate_backend([r for r in scored if r["backend"] == name],
                                                   risk_budget, min_accepted)
        curve_rows.extend({"backend": name, **point} for point in points)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "dataset": sources, "embedding": ({"model": embedding.model_id, "sha256": embedding.fingerprint}
                                          if embedding is not None else None),
        "risk_budget_calibration": risk_budget, "min_accepted_calibration": min_accepted,
        "backends": backends,
        "notes": [
            "Thresholds use only route_calibration. The test curve is diagnostic, not a tuning set.",
            "Both calibrated gates share the structural router and server-owned proposal eligibility.",
            "Hypothetical action correctness uses the annotated label and the same simulator state.",
            "The semantic shadow never executes an action. These are not measured token savings.",
            "Hybrid scores are candidate rankings. Its proposal gate is a diagnostic simulation, not the agent route.",
        ],
    }
    write_json(output / "summary.json", report)
    _csv(output / "predictions.csv", scored)
    _csv(output / "risk_coverage.csv", curve_rows)
    return report


def summarize_live_shadow(trace_dir: Path):
    tracks = Counter()
    predictions = []
    for trial in read_rows(trace_dir / "trials.jsonl"):
        result = trial["result"]
        for step, turn in zip(trial["case"]["steps"], result["turns"]):
            observation = (turn.get("local_semantic") or {}).get("embedding_shadow")
            if not observation:
                continue
            tracks[observation["status"]] += 1
            target = step.get("expected_proposal")
            evaluated = observation["status"] == "scored" and target is not None
            match = (observation.get("hypothetical_action") == {"name": target["name"], "args": target["args"]}
                     if evaluated else None)
            tracks["labeled_actions_scored"] += int(evaluated)
            tracks["labeled_actions_matched"] += int(match is True)
            predictions.append({"case_id": trial["case"]["id"], "repeat_index": trial["repeat_index"],
                                "gold_action_match": match, **observation})
    write_json(trace_dir / "embedding_shadow.json", {"counts": dict(tracks), "observations": predictions})
