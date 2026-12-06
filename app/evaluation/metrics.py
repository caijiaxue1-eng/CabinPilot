"""Dependency-free selective-prediction and paired evaluation metrics."""
from __future__ import annotations

import math
import random
from collections import Counter

from app.agent.semantic import score_distribution
from app.evaluation.calibration_data import LABELS
from app.evaluation.scenario_scoring import equal


def ratio(n, d):
    return n / d if d else None


def distribution(scores, temperature=1.0, *, labels=LABELS):
    """Softmax of raw similarities, a score transform, not native model logits."""
    if (set(scores) != set(labels) or not math.isfinite(temperature) or temperature <= 0
            or any(not math.isfinite(v) for v in scores.values())):
        raise ValueError("Invalid score distribution")
    return score_distribution({label: scores[label] for label in labels}, temperature)


def fit_temperature(rows, *, labels=LABELS):
    """Fit a scalar on the probability-fit split only, by minimizing NLL."""
    if not rows or any(r["split"] != "prob_calibration" for r in rows):
        raise ValueError("Temperature may only be fitted on prob_calibration")
    # Deterministic bounded grid including 1.0. No external numerical dependencies.
    grid = sorted({1.0, *(math.exp(-4 + i * 0.05) for i in range(141))})

    def loss(t):
        return sum(-math.log(max(distribution(r["scores"], t, labels=labels)[r["label"]], 1e-15))
                   for r in rows) / len(rows)

    t = min(grid, key=loss)
    return {"temperature": t, "nll_before": loss(1.0), "nll_after": loss(t),
            "fit_samples": len(rows), "method": "similarity_softmax_temperature_grid"}


def class_metrics(rows, prediction_key="prediction", *, labels=LABELS):
    matrix = {label: {other: 0 for other in labels} for label in labels}
    for row in rows:
        matrix[row["label"]][row[prediction_key]] += 1
    per_class = {}
    for label in labels:
        tp = matrix[label][label]
        actual = sum(matrix[label].values())
        predicted = sum(matrix[k][label] for k in labels)
        per_class[label] = {"support": actual, "precision": ratio(tp, predicted),
                            "recall": ratio(tp, actual), "f1": ratio(2 * tp, actual + predicted)}
    fs = [m["f1"] or 0 for m in per_class.values() if m["support"]]
    return {
        "samples": len(rows), "accuracy": ratio(sum(matrix[k][k] for k in labels), len(rows)),
        "macro_f1_supported_classes": ratio(sum(fs), len(fs)), "per_class": per_class,
        "confusion_matrix": matrix,
        "non_comfort_detection_f1": per_class["other"]["f1"],
    }


def probability_metrics(rows, key, bins=10):
    buckets = [[] for _ in range(bins)]
    brier = nll = 0.0
    for row in rows:
        prob = row[key]
        winner = max(LABELS, key=prob.get)
        confidence = prob[winner]
        buckets[min(bins - 1, int(confidence * bins))].append((confidence, winner == row["label"]))
        brier += sum((prob[k] - (k == row["label"])) ** 2 for k in LABELS)
        nll -= math.log(max(prob[row["label"]], 1e-15))
    reliability = []
    ece = 0.0
    for i, group in enumerate(buckets):
        conf = ratio(sum(x[0] for x in group), len(group))
        acc = ratio(sum(x[1] for x in group), len(group))
        if group:
            ece += len(group) * abs(conf - acc)
        reliability.append({"bin": i, "lower": i / bins, "upper": (i + 1) / bins,
                            "count": len(group), "confidence": conf, "accuracy": acc})
    return {"samples": len(rows), "ece": ratio(ece, len(rows)),
            "brier_multiclass": ratio(brier, len(rows)), "nll": ratio(nll, len(rows)),
            "reliability": reliability}


def wilson_upper(errors, n, z=1.96):
    """Descriptive 95% Wilson interval upper end; not a post-selection guarantee."""
    if not n:
        return None
    p = errors / n
    return min(1.0, (p + z*z/(2*n) + z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1+z*z/n))


def selective_metrics(rows, selected):
    accepted = [r for r in rows if selected(r)]
    errors = sum(r["prediction"] != r["label"] for r in accepted)
    eligible = sum(r["reached_semantic"] for r in rows)
    return {"samples": len(rows), "reached_semantic": eligible, "accepted": len(accepted),
            "incorrect_accepted": errors, "coverage": ratio(len(accepted), len(rows)),
            "coverage_of_semantic_reached": ratio(len(accepted), eligible),
            "risk": ratio(errors, len(accepted)), "risk_wilson_upper_95": wilson_upper(errors, len(accepted)),
            "accepted_non_comfort": sum(r["label"] == "other" for r in accepted)}


def accepts_threshold(row, threshold):
    # The experimental threshold cannot bypass the old structural guards, scope,
    # winner margin or server proposal availability.
    return threshold is not None and row["route_eligible"] and row["confidence"] >= threshold


def risk_curve(rows):
    thresholds = [None, *sorted({0.0, 1.0, *(r["confidence"] for r in rows if r["route_eligible"])}, reverse=True)]
    return [{"threshold": threshold, **selective_metrics(rows, lambda row: accepts_threshold(row, threshold))}
            for threshold in thresholds]


def choose_threshold(rows, budget=0.05, min_accepted=10):
    if not rows or any(r["split"] != "route_calibration" for r in rows):
        raise ValueError("Route threshold may only be selected on route_calibration")
    if not 0 <= budget < 1 or min_accepted < 1:
        raise ValueError("Invalid risk budget or minimum sample support")
    possible = [r for r in risk_curve(rows) if r["accepted"] >= min_accepted and r["risk"] <= budget]
    if not possible:
        return {"threshold": None, "status": "defer_all_insufficient_evidence", "budget": budget,
                "min_accepted": min_accepted}
    selected = max(possible, key=lambda r: (r["accepted"], -r["risk"], r["threshold"]))
    return {**selected, "status": "empirical_threshold_only", "budget": budget, "min_accepted": min_accepted}


def forced_choice_aurc(rows):
    """Right-step empirical integral on all forced choices (tie groups intact)."""
    groups = {}
    for row in rows:
        groups.setdefault(row["confidence"], []).append(row)
    n = errors = 0
    area = 0.0
    for conf in sorted(groups, reverse=True):
        group = groups[conf]
        n += len(group)
        errors += sum(r["prediction"] != r["label"] for r in group)
        area += len(group) / len(rows) * errors / n
    return area if rows else None


def conformal_quantile(rows, alpha=0.1):
    """Split-conformal score 1-p(y); coverage requires exchangeability."""
    if not rows or any(r["split"] != "route_calibration" for r in rows) or not 0 < alpha < 1:
        raise ValueError("Conformal quantile requires route_calibration and 0 < alpha < 1")
    scores = sorted(1-r["probabilities"][r["label"]] for r in rows)
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return scores[k-1] if k <= len(scores) else 1.0


def conformal_metrics(rows, q):
    sets = [[k for k in LABELS if 1-r["probabilities"][k] <= q + 1e-12] for r in rows]
    singles = [(r, candidates[0]) for r, candidates in zip(rows, sets) if len(candidates) == 1]
    return {"samples": len(rows), "empirical_set_coverage": ratio(sum(r["label"] in s for r, s in zip(rows, sets)), len(rows)),
            "mean_set_size": ratio(sum(map(len, sets)), len(rows)), "empty_sets": sum(not s for s in sets),
            "singleton_sets": len(singles), "singleton_error_rate": ratio(sum(r["label"] != k for r, k in singles), len(singles)),
            "set_size_counts": dict(Counter(map(len, sets)))}


def slot_counts(expected, predicted):
    """Exact key/value match, with type-aware numeric equality; scored only where labeled."""
    predicted = predicted or {}
    tp = sum(k in predicted and equal(value, predicted[k]) for k, value in expected.items())
    return {"tp": tp, "fp": len(predicted)-tp, "fn": len(expected)-tp}


def slot_f1(counts):
    return ratio(2*counts["tp"], 2*counts["tp"]+counts["fp"]+counts["fn"])


def paired_statistics(before, after, *, seed=20261124, bootstrap=2000):
    """Input maps case ID -> paired per-repeat pass flags; resample whole cases."""
    if set(before) != set(after) or not before or bootstrap < 1:
        raise ValueError("Paired statistics require the same nonempty case set")
    if any(not before[k] or len(before[k]) != len(after[k]) for k in before):
        raise ValueError("Mismatched repeat counts")
    keys = sorted(before)
    deltas = [sum(int(b)-int(a) for a, b in zip(before[k], after[k])) / len(before[k]) for k in keys]
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(deltas, k=len(keys))) / len(keys) for _ in range(bootstrap))
    pass_all_before = [all(before[k]) for k in keys]
    pass_all_after = [all(after[k]) for k in keys]
    gains = sum(not a and b for a, b in zip(pass_all_before, pass_all_after))
    losses = sum(a and not b for a, b in zip(pass_all_before, pass_all_after))
    discordant = gains + losses
    pvalue = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(gains, losses)+1))
                 / 2**discordant) if discordant else 1.0
    return {
        "paired_cases": len(keys), "mean_case_pass_rate_delta": sum(deltas)/len(keys),
        "cluster_bootstrap_ci95": [draws[int(0.025*(bootstrap-1))], draws[int(0.975*(bootstrap-1))]],
        "bootstrap_draws": bootstrap, "seed": seed,
        "baseline_pass_all_k": sum(pass_all_before)/len(keys),
        "candidate_pass_all_k": sum(pass_all_after)/len(keys),
        "pass_all_gains": gains, "pass_all_losses": losses, "mcnemar_exact_two_sided_p": pvalue,
    }
