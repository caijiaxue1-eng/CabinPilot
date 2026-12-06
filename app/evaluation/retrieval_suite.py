"""Retrieval shadow ablation on a fixed calibration set and two test cohorts."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

from app.evaluation import intent_suite
from app.evaluation.calibration_data import ROOT, check_against_known, check_semantic, digest, load_semantic, normalized
from app.evaluation.metrics import accepts_threshold, class_metrics, distribution, fit_temperature, risk_curve
from app.evaluation.embedding_evaluation import _csv, _measure, _threshold
from app.evaluation.request_screen import FAN_LABELS, fan_direction, screen_reason
from app.evaluation.replay_compat import reference_hashes_match
from scripts.run_eval_research import write_json

DATA = ROOT / "evaluation" / "retrieval"
VARIANTS = (
    ("raw_baseline", False, False),
    ("screen_only", True, False),
    ("direction_only", False, True),
    ("combined", True, True),
)


def load_data():
    legacy, compounds, hashes = intent_suite.load_data()
    path = DATA / "semantic.tsv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        fresh = [intent_suite.Example.model_validate(row) for row in csv.DictReader(stream, delimiter="\t")]
    check_semantic([*legacy, *load_semantic(ROOT / "evaluation/authorization/semantic.tsv"), *fresh])
    check_against_known(fresh, [], external=True)
    used = {normalized(row.text) for row in compounds}
    used.update(normalized(text) for _, texts in intent_suite.PROTOTYPES for text in texts)
    if (set(row.label for row in fresh) != set(intent_suite.LABELS)
            or any(row.split != "test_candidate" or not row.id.startswith("p7_")
                   or row.label == "other" and not row.subtype or normalized(row.text) in used for row in fresh)):
        raise ValueError("Retrieval test data fails split, label or overlap checks")
    return legacy, fresh, hashes, digest(path)


def _report_files(path):
    if path.is_dir():
        return ((path / "summary.json").read_bytes(), (path / "predictions.csv").read_bytes())
    with ZipFile(path) as archive:
        summaries = [name for name in archive.namelist() if name.rsplit("/", 1)[-1] == "summary.json"]
        if len(summaries) != 1:
            raise ValueError("Expected one Intent summary.json in the archive")
        summary = summaries[0]
        return archive.read(summary), archive.read(summary.removesuffix("summary.json") + "predictions.csv")


def load_replay(path, examples, expected_hashes):
    summary_bytes, prediction_bytes = _report_files(path)
    summary = json.loads(summary_bytes)
    if (not reference_hashes_match(summary["dataset_sha256"], expected_hashes)
            or tuple(summary["label_space"]) != intent_suite.LABELS
            or summary["control"] != "offline_shadow_only"):
        raise ValueError("The replay dataset or prototypes differ from the Intent reference")
    expected = {example.id: example for example in examples}
    rows = {}
    for raw in csv.DictReader(io.StringIO(prediction_bytes.decode("utf-8-sig")), delimiter=","):
        name, sample_id = raw["backend"], raw["id"]
        item = expected.get(sample_id)
        bucket = rows.setdefault(name, {})
        if (name not in {"tfidf", "embedding"} or item is None or sample_id in bucket
                or any(raw[key] != getattr(item, key) for key in ("text", "label", "split", "family", "subtype"))):
            raise ValueError(f"Mismatched Intent prediction row: {name}/{sample_id}")
        scores = json.loads(raw["scores"])
        distribution(scores, labels=intent_suite.LABELS)
        if raw["prediction"] != max(intent_suite.LABELS, key=scores.get):
            raise ValueError(f"Intent prediction does not match its scores: {sample_id}")
        elapsed, margin = float(raw["latency_seconds"]), float(raw["margin"])
        if not all(math.isfinite(value) and value >= 0 for value in (elapsed, margin)):
            raise ValueError(f"Invalid score metadata in Intent row: {sample_id}")
        bucket[sample_id] = {
            **item.model_dump(), "prediction": raw["prediction"], "scores": scores,
            "latency_seconds": elapsed, "margin": margin,
            "reached_semantic": raw["reached_semantic"] == "True",
            "route_eligible": raw["route_eligible"] == "True", "gate_reason": raw["gate_reason"] or None,
            "candidate_action": intent_suite.shadow_action(raw["prediction"], intent_suite.REFERENCE),
            "gold_action": intent_suite.shadow_action(item.label, intent_suite.REFERENCE),
        }
    if set(rows) != set(summary["backends"]) or any(bucket.keys() != expected.keys() for bucket in rows.values()):
        raise ValueError("Incomplete Intent replay rows")
    return {name: [bucket[item.id] for item in examples] for name, bucket in rows.items()}, summary.get("embedding")


def _variant_row(base, *, apply_screen, apply_direction):
    text = base["text"]
    stronger_gate = screen_reason(text) if apply_screen else None
    direction, evidence = fan_direction(text) if apply_direction else (None, None)
    scores = base["scores"].copy()
    old = base["prediction"]
    prediction = old
    if old in FAN_LABELS and direction is not None and direction != old and base["margin"] > 0:
        scores[direction], scores[old] = scores[old], scores[direction]
        prediction = direction
    action = intent_suite.shadow_action(prediction, intent_suite.REFERENCE)
    conflict = evidence == "conflicting_fan_directions" and old in FAN_LABELS
    reason = base["gate_reason"] or stronger_gate or ("conflicting_fan_directions" if conflict else None)
    return {
        **base, "original_prediction": old, "prediction": prediction, "scores": scores,
        "screen_reason": stronger_gate, "direction_hint": direction, "direction_evidence": evidence,
        "route_eligible": bool(base["reached_semantic"] and not reason and action and base["margin"] > 0),
        "gate_reason": reason, "candidate_action": action,
    }


def _record_metrics(test):
    changed = [row for row in test if row["original_prediction"] != row["prediction"]]
    fan_rows = [row for row in test if row["label"] in FAN_LABELS]
    return {
        "classification": class_metrics(test, labels=intent_suite.LABELS),
        "proposal_gate": _measure(test, lambda row: row["calibration_gate_accepts"]),
        "non_comfort_breakdown": intent_suite._other_metrics(test),
        "fan_direction": {
            "samples": len(fan_rows),
            "more_as_less": sum(row["label"] == "more_fan" and row["prediction"] == "less_fan" for row in fan_rows),
            "less_as_more": sum(row["label"] == "less_fan" and row["prediction"] == "more_fan" for row in fan_rows),
            "reranked_rows": len(changed),
            "corrected_rows": sum(row["prediction"] == row["label"] for row in changed),
            "formerly_correct_rows_changed": sum(row["original_prediction"] == row["label"] for row in changed),
        },
        "screen": {
            "matches": sum(bool(row["screen_reason"]) for row in test),
            "additional_non_comfort_candidates_blocked": sum(
                row["label"] == "other" and row["original_route_eligible"] and bool(row["screen_reason"]) for row in test
            ),
            "additional_comfort_candidates_blocked": sum(
                row["label"] != "other" and row["original_route_eligible"] and bool(row["screen_reason"]) for row in test
            ),
        },
    }


def _evaluate_variants(backends, budget, min_accepted):
    summaries, predictions, curves = {}, [], []
    for backend, source_rows in backends.items():
        variants = summaries.setdefault(backend, {})
        for variant, use_screen, use_direction in VARIANTS:
            rows = [
                {"backend": backend, "variant": variant, "original_route_eligible": base["route_eligible"],
                 **_variant_row(base, apply_screen=use_screen, apply_direction=use_direction)}
                for base in source_rows
            ]
            fit = fit_temperature([row for row in rows if row["split"] == "prob_calibration"], labels=intent_suite.LABELS)
            for row in rows:
                row["confidence"] = max(distribution(row["scores"], fit["temperature"], labels=intent_suite.LABELS).values())
            calibration = [row for row in rows if row["split"] == "route_calibration"]
            choice = _threshold(calibration, budget, min_accepted)
            for row in rows:
                row["cohort"] = ("challenge_set" if row["id"].startswith("p7_") else "reference_set"
                                 if row["split"] == "test_candidate" else row["split"])
                row["calibration_gate_accepts"] = accepts_threshold(row, choice["threshold"])
            branch = {
                "fit_temperature": fit, "route_threshold": choice,
                "calibration_selected": _measure(calibration, lambda row: row["calibration_gate_accepts"]),
                "tests": {},
            }
            for cohort in ("reference_set", "challenge_set"):
                test = [row for row in rows if row["cohort"] == cohort]
                if test:
                    branch["tests"][cohort] = _record_metrics(test)
                    curves.extend({"backend": backend, "variant": variant, "cohort": cohort, **point}
                                  for point in risk_curve(test))
            variants[variant] = branch
            predictions.extend(rows)
    return summaries, predictions, curves


def evaluate(legacy, fresh, hashes, challenge_hash, *, embedding, replay, output, budget, min_accepted):
    if replay is not None:
        source_rows, model = load_replay(replay, legacy, hashes)
    else:
        examples = [*legacy, *fresh]
        source_rows = {"tfidf": intent_suite._single_rows(examples, intent_suite._tfidf)}
        model = None
        if embedding is not None:
            source_rows["embedding"] = intent_suite._single_rows(examples, embedding.score)
            model = {"model": embedding.model_id, "sha256": embedding.fingerprint}
    summaries, predictions, curves = _evaluate_variants(source_rows, budget, min_accepted)
    report = {
        "experiment": "retrieval_shadow_only", "mode": "reference_score_replay" if replay is not None else "local_scoring",
        "reference_dataset_sha256": hashes, "challenge_sha256": challenge_hash if replay is None else None,
        "challenge_status": "visible_new_challenge" if replay is None else "not_scored_in_replay",
        "embedding": model, "risk_budget_calibration": budget, "min_accepted_calibration": min_accepted,
        "backends": summaries,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", report)
    _csv(output / "predictions.csv", predictions)
    _csv(output / "risk_coverage.csv", curves)
    return report
