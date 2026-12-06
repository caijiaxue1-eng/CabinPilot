"""Replay Retrieval BGE scores and evaluate lightweight reranking offline."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from app.evaluation import intent_suite, retrieval_suite
from app.evaluation.metrics import accepts_threshold, distribution, fit_temperature, risk_curve
from app.evaluation.embedding_evaluation import _csv, _measure, _threshold
from app.evaluation.request_screen import FAN_LABELS, fan_direction, screen_reason
from app.evaluation.report import percentile
from scripts.evaluate_lexical import combine_shortlist, load_bge, top_labels
from scripts.run_eval_research import write_json

LABELS = intent_suite.LABELS
RISK_BUDGET = 0.05
MIN_ACCEPTED = 10
LEXICAL_WEIGHTS = (0.0, 0.15, 0.30, 0.60, 1.0)
FAN_WEIGHTS = (0.0, 0.03, 0.06, 0.12)


def rerank_scores(bge, lexical, direction, lexical_weight, fan_weight):
    scores = {label: bge[label] + lexical_weight * lexical[label] for label in LABELS}
    if direction in FAN_LABELS:
        opposite = "less_fan" if direction == "more_fan" else "more_fan"
        scores[direction] += fan_weight
        scores[opposite] -= fan_weight
    return scores


def fit_reranker(rows):
    """Fit shared weights before applying either candidate list."""
    if not rows or any(row["split"] != "prob_calibration" for row in rows):
        raise ValueError("Rerank weights must use only the fixed probability calibration split")
    best = None
    for lexical_weight in LEXICAL_WEIGHTS:
        for fan_weight in FAN_WEIGHTS:
            scored = [
                {"split": row["split"], "label": row["label"],
                 "scores": rerank_scores(row["scores"], row["lexical"], row["fan_hint"],
                                         lexical_weight, fan_weight)}
                for row in rows
            ]
            fit = fit_temperature(scored, labels=LABELS)
            if best is None or fit["nll_after"] < best["fit_temperature"]["nll_after"]:
                best = {"lexical_weight": lexical_weight, "fan_weight": fan_weight,
                        "fit_temperature": fit}
    return best


def load_rows(report_path):
    legacy, fresh, hashes, challenge = retrieval_suite.load_data()
    examples = [*legacy, *fresh]
    bge, model = load_bge(report_path, examples, hashes, challenge)
    challenge_ids = {row.id for row in fresh}
    rows = []
    for row in intent_suite._single_rows(examples, intent_suite._tfidf):
        bge_scores = bge[row["id"]]
        bge_top3 = top_labels(bge_scores)
        bge_top1 = bge_top3[0]
        fan_hint, fan_evidence = fan_direction(row["text"])
        rows.append({
            **row, "prediction": bge_top1, "scores": bge_scores, "lexical": row["scores"],
            "gate_reason": row["gate_reason"] or screen_reason(row["text"]),
            "margin": bge_scores[bge_top1] - bge_scores[bge_top3[1]],
            "cohort": ("challenge_set" if row["id"] in challenge_ids else "reference_set"
                       if row["split"] == "test_candidate" else row["split"]),
            "fan_hint": fan_hint, "fan_evidence": fan_evidence, "bge_top3": bge_top3,
            "dual_top3": combine_shortlist(bge_top3, top_labels(row["scores"], positive_only=True)),
        })
    return rows, hashes, challenge, model


def make_row(source, mode, candidates, ranked, scores, latency_ns=None):
    label = ranked[0]
    reason = source["gate_reason"]
    if reason is None and source["fan_evidence"] == "conflicting_fan_directions" and label in FAN_LABELS:
        reason = "conflicting_fan_directions"
    action = intent_suite.shadow_action(label, intent_suite.REFERENCE)
    margin = scores[label] - scores[ranked[1]]
    return {
        **{key: source[key] for key in ("id", "split", "cohort", "label", "subtype", "text", "reached_semantic")},
        "variant": mode, "candidates": candidates, "ranking": ranked, "prediction": label,
        "scores": scores, "margin": margin, "gate_reason": reason, "candidate_action": action,
        "gold_action": source["gold_action"], "bge_top1": source["prediction"],
        "route_eligible": bool(source["reached_semantic"] and not reason and action and margin > 0),
        "fan_hint": source["fan_hint"], "fan_evidence": source["fan_evidence"],
        "rerank_latency_ns": latency_ns,
    }


def rerank_row(source, mode, candidate_key, fitted):
    candidates = source[candidate_key]
    started = perf_counter_ns()
    scores = rerank_scores(source["scores"], source["lexical"], source["fan_hint"],
                           fitted["lexical_weight"], fitted["fan_weight"])
    ranking = sorted(candidates, key=scores.get, reverse=True)
    latency_ns = perf_counter_ns() - started
    return make_row(source, mode, candidates, ranking, scores, latency_ns)


def calibrate(rows, temperature):
    for row in rows:
        # The denominator uses all eight scores in every arm. A shorter list
        # cannot inflate confidence just by discarding alternative labels.
        row["confidence"] = distribution(row["scores"], temperature, labels=LABELS)[row["prediction"]]
    calibration = [r for r in rows if r["split"] == "route_calibration"]
    selected = _threshold(calibration, RISK_BUDGET, MIN_ACCEPTED)
    points = risk_curve(calibration)
    for row in rows:
        row["calibration_gate_accepts"] = accepts_threshold(row, selected["threshold"])
    return selected, points


def summarize(rows, reference):
    top1 = sum(row["prediction"] == row["label"] for row in rows)
    recalled = sum(row["label"] in row["candidates"] for row in rows)
    fan_rows = [row for row in rows if row["label"] in FAN_LABELS]
    p95 = percentile(sorted(row["rerank_latency_ns"] for row in rows
                            if row["rerank_latency_ns"] is not None), .95)
    return {
        "samples": len(rows), "top1_correct": top1, "top1_accuracy": top1 / len(rows),
        "candidate_hits": recalled, "candidate_recall": recalled / len(rows),
        "ranking_misses_with_gold_present": recalled - top1, "fan_samples": len(fan_rows),
        "fan_reversals": sum(row["prediction"] in FAN_LABELS and row["prediction"] != row["label"]
                             for row in fan_rows),
        "corrected_vs_bge": sum(row["prediction"] == row["label"] and reference[row["id"]] != row["label"]
                               for row in rows),
        "regressed_vs_bge": sum(row["prediction"] != row["label"] and reference[row["id"]] == row["label"]
                                for row in rows),
        "rerank_compute_p95_ms": p95 / 1_000_000 if p95 is not None else None,
        "shadow_gate": _measure(rows, lambda row: row["calibration_gate_accepts"]),
    }


def run(report_path, output):
    source, hashes, challenge, model = load_rows(report_path)
    fitted = fit_reranker([row for row in source if row["split"] == "prob_calibration"])
    baseline, direction_rule, bge_rerank, dual_rerank = [], [], [], []
    for row in source:
        bge_top3 = row["bge_top3"]
        baseline.append(make_row(row, "bge_top3", bge_top3, bge_top3, row["scores"]))
        direction = retrieval_suite._variant_row(row, apply_screen=False, apply_direction=True)
        direction_top3 = top_labels(direction["scores"])
        direction_rule.append(make_row(row, "direction_rule", direction_top3, direction_top3, direction["scores"]))
        bge_rerank.append(rerank_row(row, "bge_top3_rerank", "bge_top3", fitted))
        dual_rerank.append(rerank_row(row, "dual_top3_rerank", "dual_top3", fitted))

    report = {
        "experiment": "cabinpilot_rerank_shadow", "embedding_replay": model,
        "reference_dataset_sha256": hashes, "challenge_sha256": challenge,
        "candidate_budget": 3, "ranker": "linear_bge_and_tfidf_with_existing_fan_evidence",
        "weight_grid": {"lexical": LEXICAL_WEIGHTS, "fan": FAN_WEIGHTS},
        "fit_split": "prob_calibration", "threshold_split": "route_calibration",
        "calibration_error_budget": RISK_BUDGET, "min_calibration_accepts": MIN_ACCEPTED,
        "fitted_ranker": fitted, "variants": {},
    }
    reference = {row["id"]: row["prediction"] for row in baseline}
    all_rows, curves = [], []
    for rows in (baseline, direction_rule, bge_rerank, dual_rerank):
        name = rows[0]["variant"]
        fit = (fitted["fit_temperature"] if name in {"bge_top3_rerank", "dual_top3_rerank"}
               else fit_temperature([row for row in rows if row["split"] == "prob_calibration"], labels=LABELS))
        threshold, calibration_curve = calibrate(rows, fit["temperature"])
        max_support = max((p["accepted"] for p in calibration_curve if p["accepted"]
                           and p["risk"] <= RISK_BUDGET and not p["accepted_non_comfort"]), default=0)
        variant = {"fit_temperature": fit, "threshold": threshold,
                   "calibration_max_accepted_under_error_budget": max_support, "tests": {}}
        curves.extend({"variant": name, "cohort": "route_calibration", **p} for p in calibration_curve)
        for cohort in ("all_test", "reference_set", "challenge_set"):
            test = [row for row in rows if row["split"] == "test_candidate"
                    and (cohort == "all_test" or row["cohort"] == cohort)]
            result = summarize(test, reference)
            variant["tests"][cohort] = result
            curves.extend({"variant": name, "cohort": cohort, **p} for p in risk_curve(test))
            gate = result["shadow_gate"]
            print(f"{name:18} {cohort:17} Top-1 {result['top1_correct']}/{len(test)}  "
                  f"Top-3 {result['candidate_hits']}/{len(test)}  fan reversals {result['fan_reversals']}  "
                  f"accepted {gate['accepted']} (errors {gate['incorrect_accepted']})", flush=True)
        report["variants"][name] = variant
        all_rows.extend(rows)

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", report)
    _csv(output / "predictions.csv", all_rows)
    _csv(output / "risk_coverage.csv", curves)
    print(f"Report directory: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bge-report", required=True, type=Path, help="Retrieval local-scoring ZIP or directory")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or retrieval_suite.ROOT / "evaluation_reports" / "rerank_shadow" / uuid4().hex[:12]
    run(args.bge_report, output)


if __name__ == "__main__":
    main()
