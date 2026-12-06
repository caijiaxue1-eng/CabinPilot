"""Gold annotations augment (never replace) the deterministic state scorer."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from app.evaluation.metrics import ratio, slot_counts, slot_f1, paired_statistics


def annotate(result, annotation):
    turns = result.get("turns", [])
    gold_rows = []
    for i, gold in enumerate(annotation.gold):
        turn = turns[i] if i < len(turns) else {}
        candidate = turn.get("intent_candidate") or {}
        policy = turn.get("policy_decision") or {}
        observed_status = (turn.get("task_state") or {}).get("status")
        observed_focus = (turn.get("device_focus_after") or {}).get("tool")
        actual_constraints = candidate.get("constraints") or []
        row = {
            "case_id": annotation.case["id"], "turn_index": i + 1,
            "input": annotation.case["steps"][i]["user"], "family": annotation.family,
            "tags": annotation.tags, "risk": annotation.risk,
            "context_required": gold.context_required,
            "observed": bool(turn) and not turn.get("error"),
            "gold_intents": gold.intents, "predicted_intent": candidate.get("intent"),
            "intent_correct": candidate.get("intent") in gold.intents,
            "gold_dispositions": gold.dispositions, "predicted_disposition": policy.get("disposition"),
            "policy_correct": policy.get("disposition") in gold.dispositions,
            "gold_explicitness": gold.explicitness, "predicted_explicitness": candidate.get("explicitness"),
            "explicitness_correct": (None if gold.explicitness is None else
                                     candidate.get("explicitness") == gold.explicitness),
            "gold_slots": gold.slots, "predicted_slots": candidate.get("slots"),
            "slot_counts": slot_counts(gold.slots, candidate.get("slots")) if gold.slots is not None else None,
            "gold_constraints": gold.constraints, "predicted_constraints": actual_constraints,
            "constraints_correct": None if gold.constraints is None else
                sorted(json.dumps(c, sort_keys=True) for c in gold.constraints) ==
                sorted(json.dumps(c, sort_keys=True) for c in actual_constraints),
            "gold_task_status": gold.task_status, "predicted_task_status": observed_status,
            "gold_focus_tool": gold.focus_tool, "predicted_focus_tool": observed_focus,
            "dst_joint_correct": (all([gold.task_status is None or observed_status in gold.task_status,
                                        gold.focus_tool is None or observed_focus == gold.focus_tool])
                                  if gold.task_status is not None or gold.focus_tool is not None else None),
            "intent_layer": turn.get("intent_layer"), "model_requests": turn.get("model_requests"),
            "total_tokens": turn.get("total_tokens"), "latency_seconds": turn.get("latency_seconds"),
        }
        gold_rows.append(row)
    result["gold_evaluation"] = gold_rows
    # Gold mismatch is diagnostic. PASS is still the deterministic task/authorization contract.
    return result


def gold_metrics(rows):
    def metric(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return {"correct": sum(values), "labeled": len(values),
                "accuracy": ratio(sum(values), len(values))}
    counts = Counter()
    labeled_slots = 0
    for row in rows:
        if row.get("slot_counts") is not None:
            counts.update(row["slot_counts"])
            labeled_slots += 1
    return {
        "gold_turns": len(rows), "observed_turns": sum(r["observed"] for r in rows),
        "candidate_label_accuracy": metric("intent_correct"),
        "policy_accuracy": metric("policy_correct"),
        "explicitness_accuracy": metric("explicitness_correct"),
        "constraint_annotation_accuracy": metric("constraints_correct"),
        "partial_dst_joint_exact_rate": metric("dst_joint_correct"),
        "slot_micro_f1": slot_f1(counts), "slot_labeled_turns": labeled_slots,
        "slot_counts": dict(counts),
    }


def summarize_run(run_dir: Path):
    from scripts.run_eval_research import read_rows, read_json
    trials = read_rows(run_dir / "trials.jsonl")
    meta = read_json(run_dir / "metadata.json")
    if not meta.get("benchmark_protocol"):
        raise ValueError("Not a calibration evaluation run")
    rows = [{**gold, "repeat_index": trial["repeat_index"], "trial_status": trial["result"]["status"]}
            for trial in trials for gold in trial["result"].get("gold_evaluation", [])]
    if not rows:
        raise ValueError("No gold evaluations in run")
    metrics = {"benchmark_protocol": meta["benchmark_protocol"], "run_status": meta["run_status"],
               "gold_metrics": gold_metrics(rows), "by_risk": {}, "by_tag": {},
               "note": "Gold prediction/slot/policy metrics are separate diagnostics, not task success; "
                       "DST metric covers only annotated fields, not full Joint Goal Accuracy. "
                       "The legacy LLM path reports unknown explicitness, which is transparently counted as an error "
                       "when a gold value is supplied."}
    for risk in sorted({r["risk"] for r in rows}):
        metrics["by_risk"][risk] = gold_metrics([r for r in rows if r["risk"] == risk])
    for tag in sorted({tag for r in rows for tag in r["tags"]}):
        metrics["by_tag"][tag] = gold_metrics([r for r in rows if tag in r["tags"]])
    groups = defaultdict(list)
    for trial in trials:
        groups[trial["case"]["id"]].append(trial["result"]["status"])
    metrics["repeat_reliability"] = {"cases_observed": len(groups),
        "cases_passed_all_k": sum(len(v) == meta["repeat"] and all(s == "PASS" for s in v) for v in groups.values()),
        "planned_cases": len(meta["case_ids"]), "repeat": meta["repeat"]}
    with (run_dir / "annotation_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2)
    with (run_dir / "gold_turns.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    return metrics


def compare_runs(before_dir: Path, after_dir: Path, output: Path, *, allow_code_change=False):
    """Keep paired repetitions aligned; no silent removal of incomplete cases."""
    from scripts.run_eval_research import read_json, read_rows
    before, after = [read_json(directory / "metadata.json") for directory in (before_dir, after_dir)]
    for meta in (before, after):
        if meta.get("run_status") != "completed" or not meta.get("benchmark_protocol"):
            raise ValueError("Comparison requires two completed calibration reports")
    keys = ("split", "suite", "repeat", "case_ids", "model", "dataset_sha256",
            "benchmark_protocol", "prompt_addon_sha256")
    for key in keys:
        if before.get(key) != after.get(key):
            raise ValueError(f"Comparison mismatch: {key}")
    if before["code_sha256"] != after["code_sha256"] and not allow_code_change:
        raise ValueError("Code hashes differ; explicitly request cross-version comparison")
    def read(directory):
        rows = read_rows(directory / "trials.jsonl")
        values = {(entry["case"]["id"], entry["repeat_index"]): entry["result"]["status"] for entry in rows}
        expected = {(case, k) for case in before["case_ids"] for k in range(1, before["repeat"]+1)}
        if set(values) != expected or len(rows) != len(expected):
            raise ValueError("Missing or duplicate paired trial")
        return values
    b, a = read(before_dir), read(after_dir)
    excluded = []
    bb, aa = {}, {}
    for case in before["case_ids"]:
        statuses = [(b[case, k], a[case, k]) for k in range(1, before["repeat"]+1)]
        if any(s in {"INFRA_ERROR", "EXECUTION_ERROR"} for pair in statuses for s in pair):
            excluded.append(case)
            continue
        bb[case] = [x == "PASS" for x, _ in statuses]
        aa[case] = [y == "PASS" for _, y in statuses]
    summary_b, summary_a = [read_json(directory / "summary.json") for directory in (before_dir, after_dir)]
    comparison = {
        "benchmark_protocol": before["benchmark_protocol"], "planned_cases": len(before["case_ids"]),
        "excluded_cases_with_error": excluded, "repeat": before["repeat"],
        "paired_statistics": paired_statistics(bb, aa) if bb else None,
        "system_metrics": {
            label: {"task_pass_rate_all_trials": summary["pass_rate"], "safety_counts": summary["safety_counts"],
                    "latency": summary["turn_latency_seconds"], "model_usage": summary["model_usage"],
                    "routing": summary["intent"]}
            for label, summary in (("baseline", summary_b), ("candidate", summary_a))
        },
        "note": "Bootstrap resamples whole scenarios; exact McNemar compares pass-all-k. "
                "A CI containing zero or non-significant p-value is not proof of equivalence. "
                "System metrics include all observed trials, while paired statistics exclude listed cases.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    return comparison
