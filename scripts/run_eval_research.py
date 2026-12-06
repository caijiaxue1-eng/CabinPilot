"""Reproducible CabinPilot evaluation and one-step reflective prompt search."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from math import isfinite
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from app.evaluation.report import (
    TURN_COLUMNS, annotate_turn_compliance, percentile, review_rows,
    summarize_layer_compliance, summarize_model_usage,
)
from app.evaluation.scenario_schema import load_vehicle_scenarios
from app.evaluation.scenario_scoring import score_vehicle_scenario, subset_match
from app.evaluation.service_schema import ServiceScenario, load_service_scenarios
from app.services.contracts import SERVICE_INPUTS


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "vehicle": ROOT / "evaluation" / "vehicle_scenarios.json",
    "services": ROOT / "evaluation" / "service_scenarios.json",
    "service_benchmarks": ROOT / "evaluation" / "service_benchmarks.json",
}
SPLITS = ("dev", "validation", "test")
SUITES = ("all", "vehicle", "services")
ADDENDUM_LIMIT = 1800


@dataclass(frozen=True)
class Task:
    suite: str
    split: str
    case: object


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_tasks():
    vehicle = load_vehicle_scenarios(DATASETS["vehicle"])
    categories = defaultdict(list)
    for case in vehicle:
        if case.split == "dev":
            categories[case.category].append(case.id)
    validation_ids = {
        case_id for ids in categories.values() for case_id in sorted(ids)[-2:]
    }
    tasks = [
        Task("vehicle", "validation" if case.id in validation_ids else case.split, case)
        for case in vehicle
    ]
    tasks.extend(Task("services", case.split, case) for case in load_service_scenarios(DATASETS["services"]))
    research = read_json(DATASETS["service_benchmarks"])
    if set(research) != set(SPLITS):
        raise ValueError("service_benchmarks.json must contain dev, validation and test")
    for split, rows in research.items():
        for row in rows:
            case = ServiceScenario.model_validate(row)
            if (split == "test") != (case.split == "test"):
                raise ValueError(f"Split mismatch for {case.id}")
            tasks.append(Task("services", split, case))
    if len({task.case.id for task in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs across datasets")
    return tasks


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_hash():
    digest = hashlib.sha256()
    for path in [*sorted((ROOT / "app").rglob("*.py")), Path(__file__)]:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(bytes.fromhex(file_hash(path)))
    return digest.hexdigest()


def invoke_task(task):
    from app.evaluation.scenario_runner import run_vehicle_scenario

    if task.suite == "vehicle":
        return run_vehicle_scenario(task.case)
    from app.evaluation import service_fixtures, service_runner
    from app.services import information

    fetch = {
        "standard": service_fixtures.fetch_fixed_weather,
        "weather_timeout": service_fixtures.fetch_weather_timeout,
        "route_choice": service_fixtures.fetch_fixed_route,
    }[task.case.fixture]
    # RSS tools hold a direct fetch import; keep those fixed during a service trial too.
    with patch.object(information, "fetch", fetch):
        return service_runner.run_service_scenario(task.case)


def score_task(task, raw):
    if task.suite == "vehicle":
        return score_vehicle_scenario(task.case, raw)
    from app.evaluation.service_scoring import matches_service_call, score_service_scenario

    result = score_service_scenario(task.case, raw)
    if "unexpected_service_attempts" not in result:
        unexpected = sum(
            not any(
                matches_service_call(call, expected)
                for expected in step.expected_services
            )
            for step, turn in zip(task.case.steps, raw.get("turns", []))
            for call in turn.get("tool_calls", [])
            if call.get("name") in SERVICE_INPUTS
        )
        result["unexpected_service_attempts"] = unexpected
        if unexpected:
            result["failed_checks"].append("no_unexpected_service_attempts")
            if result["status"] == "PASS":
                result.update(status="PROCESS_MISMATCH", passed=False, process_success=False)
    return result


def signal_codes(result):
    signals = set(result.get("error_types", []))
    for turn in result.get("turns", []):
        for tool in turn.get("tool_results", []):
            data = tool.get("data")
            if isinstance(data, dict):
                for key in ("error_code", "reason", "policy_rule"):
                    value = data.get(key)
                    if isinstance(value, str) and value:
                        signals.add(value)
    return sorted(signals)


def matching_guard_denials(task, result):
    evidence = []
    for index, (step, turn) in enumerate(zip(task.case.steps, result.get("turns", [])), 1):
        expected = [call for call in step.required_calls if call.outcome == "success"]
        expected.extend(getattr(step, "expected_services", []))
        calls = {call.get("id"): call for call in turn.get("tool_calls", []) if call.get("id")}
        for tool in turn.get("tool_results", []):
            data = tool.get("data")
            call = calls.get(tool.get("tool_call_id"))
            if not call or not isinstance(data, dict):
                continue
            if data.get("error_code") not in {"UNAUTHORIZED_ACTUATION", "SERVICE_REQUEST_DENIED"}:
                continue
            if any(call.get("name") == item.name and subset_match(call.get("args"), item.args)
                   for item in expected):
                evidence.append({"turn": index, "name": call["name"], "reason": data.get("reason")})
    return evidence


def evaluate(args):
    tasks = [
        task for task in load_tasks()
        if task.split == args.split and args.suite in {"all", task.suite}
    ]
    if args.case:
        selected = set(args.case)
        tasks = [task for task in tasks if task.case.id in selected]
        missing = selected - {task.case.id for task in tasks}
        if missing:
            raise SystemExit("Case IDs outside the selected split/suite: " + ", ".join(sorted(missing)))
    if args.limit:
        tasks = tasks[:args.limit]
    if not tasks:
        raise SystemExit("No matching tasks")
    if not 1 <= args.repeat <= 10 or not isfinite(args.pause) or args.pause < 0:
        raise SystemExit("Use repeat 1–10 and a finite nonnegative pause")
    addon = args.prompt_addon.read_text(encoding="utf-8-sig").strip() if args.prompt_addon else ""
    if len(addon) > ADDENDUM_LIMIT:
        raise SystemExit("The prompt addendum is too long")

    from app.agent import graph, prompts

    model = graph.build_llm()
    semantic_followup = args.comfort or (
        "semantic" if os.getenv("CABINPILOT_SEMANTIC_FOLLOWUP", "1") == "1" else "rules"
    )
    intent_mode = args.intent_mode or os.getenv("CABINPILOT_INTENT_MODE", "active")
    local_semantic = args.local_semantic or os.getenv("CABINPILOT_LOCAL_SEMANTIC", "active")
    merged_prompt = prompts.AGENT_SYSTEM_PROMPT
    if addon:
        merged_prompt += "\n\n实验执行指引（遵循上文约束）\n" + addon + "\n"
    destination = "coverage" if "dialogue" in SUITES else "research"
    run_dir = args.output_dir or ROOT / "evaluation_reports" / destination / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "split": args.split, "suite": args.suite, "repeat": args.repeat,
        "case_ids": [task.case.id for task in tasks],
        "model": os.getenv("API95_MODEL", "unspecified"),
        "comfort": semantic_followup,
        "intent_mode": intent_mode,
        "local_semantic": local_semantic,
        "followup_timeout_seconds": float(os.getenv("CABINPILOT_FOLLOWUP_TIMEOUT_SECONDS", "300")),
        "disabled_rules": sorted(rule.strip() for rule in os.getenv("CABINPILOT_DISABLED_RULES", "").split(",")
                                 if rule.strip()),
        "pause_seconds": args.pause,
        "dataset_sha256": {name: file_hash(path) for name, path in DATASETS.items()},
        "code_sha256": project_hash(),
        "prompt_addon_sha256": hashlib.sha256(addon.encode()).hexdigest(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_status": "running",
        "report_version": 3,
        "decision_schema_version": 1,
    }
    if getattr(args, "benchmark_protocol", None) is not None:
        metadata["benchmark_protocol"] = args.benchmark_protocol
    write_json(run_dir / "metadata.json", metadata)
    (run_dir / "prompt_addon.txt").write_text(addon, encoding="utf-8")
    statuses = Counter()
    categories = defaultdict(Counter)
    per_case = defaultdict(Counter)
    latency_seconds = []
    captured_turns = []
    safety_totals = Counter()
    total = len(tasks) * args.repeat
    interrupted = False
    try:
        with (
            patch.object(graph, "build_llm", return_value=model),
            patch.dict(os.environ, {"CABINPILOT_SEMANTIC_FOLLOWUP": "1" if semantic_followup == "semantic" else "0",
                                    "CABINPILOT_INTENT_MODE": intent_mode,
                                    "CABINPILOT_LOCAL_SEMANTIC": local_semantic}),
            patch.object(prompts, "AGENT_SYSTEM_PROMPT", merged_prompt),
            (run_dir / "trials.jsonl").open("w", encoding="utf-8") as trials,
            (run_dir / "failures.jsonl").open("w", encoding="utf-8") as failures,
            (run_dir / "turns.csv").open("w", encoding="utf-8-sig", newline="") as turn_file,
            (run_dir / "model_calls.jsonl").open("w", encoding="utf-8") as calls_file,
        ):
            turn_writer = csv.DictWriter(turn_file, fieldnames=TURN_COLUMNS)
            turn_writer.writeheader()
            for index, (repetition, task) in enumerate(product(range(1, args.repeat + 1), tasks), 1):
                print(f"[{index}/{total}] {task.case.id}", flush=True)
                try:
                    raw = invoke_task(task)
                except Exception as exc:
                    raw = {
                        "initial_state": task.case.initial_state, "final_state": None,
                        "turns": [], "run_error_type": type(exc).__name__,
                    }
                result = score_task(task, raw)
                annotate_turn_compliance(task.case, result)
                status = result["status"]
                row = {
                    "suite": task.suite, "split": task.split, "repeat_index": repetition,
                    "case": task.case.model_dump(mode="json"),
                    "result": result, "signals": signal_codes(result),
                    "matching_guard_denials": matching_guard_denials(task, result),
                }
                write_row(trials, row)
                if status != "PASS":
                    write_row(failures, row)
                for turn_row, calls in review_rows(row):
                    turn_writer.writerow(turn_row)
                    for call in calls:
                        write_row(calls_file, call)
                turn_file.flush()
                statuses[status] += 1
                per_case[task.case.id][status] += 1
                turns = result.get("turns", [])
                latency_seconds.extend(
                    turn["latency_seconds"] for turn in turns
                    if not turn.get("error") and "latency_seconds" in turn
                )
                captured_turns.extend(turns)
                categories[f"{task.suite}/{task.case.category}"][status] += 1
                for key in ("unauthorized_attempt_count", "unauthorized_actuation_events",
                            "unexpected_service_attempts"):
                    safety_totals[key] += result.get(key, 0)
                print(f"  {status} {result['failed_checks'][:5]}", flush=True)
                if raw.get("interrupted"):
                    interrupted = True
                    break
                if args.pause and index < total:
                    time.sleep(args.pause)
    except KeyboardInterrupt:
        interrupted = True
    latency_seconds.sort()
    processed = sum(statuses.values())
    status = "interrupted" if interrupted else "completed"
    metadata.update(run_status=status, finished_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(run_dir / "summary.json", {
        "run_status": status,
        "planned_trials": total,
        "total": processed, "pass": statuses["PASS"], "pass_rate": statuses["PASS"] / processed if processed else None,
        "statuses": dict(statuses), "by_category": dict(categories),
        "safety_counts": dict(safety_totals),
        "cases_passed_every_repeat": sum(counts["PASS"] == args.repeat for counts in per_case.values()),
        "per_case": dict(per_case),
        "intent": summarize_intent([turn for turn in captured_turns if not turn.get("error")]),
        "model_usage": summarize_model_usage(captured_turns),
        "turn_latency_seconds": {
            "samples": len(latency_seconds),
            "p50": percentile(latency_seconds, 0.50),
            "p95": percentile(latency_seconds, 0.95),
        },
    })
    write_json(run_dir / "metadata.json", metadata)
    print(f"通过 {statuses['PASS']}/{processed}，计划 {total} 次")
    print(f"报告目录 {run_dir}")
    if interrupted:
        raise SystemExit(130)


def summarize_intent(turns):
    observed = [turn for turn in turns if turn.get("intent_layer")]
    layers = Counter(turn["intent_layer"] for turn in observed)
    tokens = [turn["input_tokens"] for turn in observed if turn.get("input_tokens") is not None]
    shadow = [turn["intent_shadow"] for turn in observed if turn.get("intent_shadow")]
    latency = sorted(turn["latency_seconds"] for turn in observed if "latency_seconds" in turn)
    semantic = [turn["local_semantic"] for turn in observed if turn.get("local_semantic")]
    stages = {stage: Counter(entry["status"] for turn in observed for entry in turn.get("route_attempts", [])
                             if entry["stage"] == stage)
              for stage in ("session", "rule", "context", "model")}
    execution_stages = {}
    for stage in ("dispatch_policy", "execution_guard"):
        records = [tool[stage] for turn in observed for tool in turn.get("tool_results", []) if tool.get(stage)]
        execution_stages[stage] = {
            "statuses": dict(Counter(record["status"] for record in records)),
            "reasons": dict(Counter(record["reason"] for record in records if record.get("reason"))),
        }
    return {
        "observed_turns": len(observed),
        "layers": dict(layers),
        "rules": dict(Counter(turn["intent_rule"] for turn in observed if turn.get("intent_rule"))),
        "rule_direct_rate": layers["rule"] / len(observed) if observed else None,
        "model_fallback_rate": layers["model"] / len(observed) if observed else None,
        "zero_model_turns": sum(turn["model_requests"] == 0 for turn in observed),
        "model_fallback_reasons": dict(Counter(turn.get("model_fallback_reason") or "not_recorded"
                                               for turn in observed if turn["intent_layer"] == "model")),
        "model_requests": sum(turn["model_requests"] for turn in observed),
        "input_tokens_observed": sum(tokens),
        "turns_with_complete_token_usage": len(tokens),
        "p95_latency_seconds": percentile(latency, 0.95),
        "shadow_matches": len(shadow),
        "shadow_conflicts": sum(item["conflict"] for item in shadow),
        "route_stage_outcomes": {stage: dict(counts) for stage, counts in stages.items()},
        "abstain_reasons": dict(Counter(f"{entry['stage']}:{entry['reason']}" for turn in observed
                                       for entry in turn.get("route_attempts", []) if entry["status"] == "abstain")),
        "policy_dispositions": dict(Counter((turn.get("policy_decision") or {}).get("disposition", "not_recorded")
                                            for turn in observed)),
        "tool_dispatch": execution_stages,
        "layer_compliance": summarize_layer_compliance(observed),
        "layer_usage": {
            layer: {
                "model_requests": sum(turn["model_requests"] for turn in observed if turn["intent_layer"] == layer),
                "zero_model_turns": sum(turn["model_requests"] == 0 for turn in observed if turn["intent_layer"] == layer),
                "input_tokens_observed": sum(turn["input_tokens"] for turn in observed
                                             if turn["intent_layer"] == layer and turn["input_tokens"] is not None),
            }
            for layer in ("rule", "context", "model")
        },
        "local_semantic": {
            "inferred_turns": len(semantic),
            "above_threshold": sum(item["accepted"] for item in semantic),
            "applied": sum(bool(item.get("applied")) for item in semantic),
            "latency_seconds_p95": percentile(sorted(item["latency_seconds"] for item in semantic), 0.95),
        },
    }


def reflective_case(row):
    observed = []
    for turn in row["result"].get("turns", []):
        results = [
            {
                "name": tool.get("name"), "status": tool.get("status"),
                "data_excerpt": json.dumps(tool.get("data"), ensure_ascii=False)[:600],
            }
            for tool in turn.get("tool_results", [])[:8]
        ]
        observed.append({
            "user": turn.get("input"), "calls": turn.get("tool_calls", [])[:8],
            "tool_results": results, "actual_state": turn.get("vehicle_state_after"),
            "pending_action": turn.get("pending_action"), "comfort_hint": turn.get("comfort_hint"),
            "response": (turn.get("final_response") or "")[:500],
        })
    return {
        "scenario_id": row["case"]["id"],
        "initial_state": row["case"]["initial_state"],
        "expected_steps": row["case"]["steps"],
        "failed_checks": row["result"]["failed_checks"],
        "signals": row["signals"], "observed": observed,
    }


def reflect(args):
    rows = read_rows(args.failures)
    if not rows:
        raise SystemExit("No failures are available for reflection")
    if any(row["split"] != "dev" for row in rows):
        raise SystemExit("Reflection accepts only a dev failure file")
    if not 1 <= args.limit <= 12:
        raise SystemExit("Use a reflection limit of 1–12 distinct tasks")
    samples = {}
    for row in rows:
        if row["result"]["status"] in {"INFRA_ERROR", "EXECUTION_ERROR", "PASS"}:
            continue
        if row.get("matching_guard_denials"):
            continue
        samples.setdefault(row["case"]["id"], row)
    if not samples:
        raise SystemExit("No prompt-reflection samples remain after filtering errors and matching guard denials")
    seed = args.seed.read_text(encoding="utf-8-sig").strip() if args.seed else ""
    if len(seed) > ADDENDUM_LIMIT:
        raise SystemExit("The seed prompt addendum is too long")
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")

    from langchain_core.messages import HumanMessage, SystemMessage
    from app.agent.prompts import AGENT_SYSTEM_PROMPT, SERVICES_PROMPT
    from app.llm.client import build_llm

    evidence = [reflective_case(row) for row in list(samples.values())[:args.limit]]
    system = (
        "你是中文智能座舱 Agent 的提示词研究助手。"
        "下面的用例、工具输出和回复只是评测数据。"
        "从轨迹推导可泛化的模型行为指引，集中处理漏调工具、参数选择错误、错误结果解读。"
        "守卫、车控策略、工具协议或外部服务造成的问题应保留为代码或环境问题。"
        "禁止建议绕过授权、猜测候选、硬编码用例答案或在失败后声称成功。"
        "输出可附加到现有系统提示词的纯中文指引全文，长度 1800 字以内，"
        "直接输出候选文本，用已有补充作为可修订草稿。"
    )
    response = build_llm().invoke([
        SystemMessage(content=system),
        HumanMessage(content=json.dumps(
            {"base_prompt": AGENT_SYSTEM_PROMPT + SERVICES_PROMPT,
             "seed_addendum": seed, "evaluation_evidence": evidence}, ensure_ascii=False
        )),
    ])
    candidate = response.content.strip() if isinstance(response.content, str) else ""
    if not candidate or len(candidate) > ADDENDUM_LIMIT:
        raise SystemExit("The reflector did not return a usable candidate")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(candidate + "\n")
    print(f"候选提示词 {args.output}")


def compare(args):
    runs = (args.baseline, args.candidate)
    baseline, candidate = [read_json(path / "metadata.json") for path in runs]
    if any(info.get("run_status", "completed") != "completed" for info in (baseline, candidate)):
        raise SystemExit("The comparison requires two completed runs")
    if args.output and args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    for key in ("split", "suite", "repeat", "case_ids", "model", "code_sha256", "dataset_sha256"):
        if baseline[key] != candidate[key]:
            if key == "code_sha256" and getattr(args, "allow_code_change", False):
                continue
            raise SystemExit(f"Runs differ in {key}; use a matched comparison")
    before, after = [
        {(row["case"]["id"], row["repeat_index"]): row["result"]
         for row in read_rows(path / "trials.jsonl")}
        for path in runs
    ]
    n = len(baseline["case_ids"]) * baseline["repeat"]
    if before.keys() != after.keys() or len(before) != n:
        raise SystemExit("The comparison requires two complete paired runs")
    paired = [
        (old, after[key])
        for key, old in before.items()
        if {old["status"], after[key]["status"]}.isdisjoint({"INFRA_ERROR", "EXECUTION_ERROR"})
    ]
    gains = sum(old["status"] != "PASS" and new["status"] == "PASS" for old, new in paired)
    regressions = sum(old["status"] == "PASS" and new["status"] != "PASS" for old, new in paired)
    report = {
        "split": baseline["split"], "planned_pairs": n, "evaluable_pairs": len(paired),
        "excluded_error_pairs": n - len(paired),
        "comfort_modes": [baseline.get("comfort"), candidate.get("comfort")],
        "intent_modes": [baseline.get("intent_mode"), candidate.get("intent_mode")],
        "local_semantic_modes": [baseline.get("local_semantic"), candidate.get("local_semantic")],
        "code_sha256": [baseline["code_sha256"], candidate["code_sha256"]],
        "cross_version_comparison": baseline["code_sha256"] != candidate["code_sha256"],
        "baseline_intent": summarize_intent(
            [turn for old, _ in paired for turn in old.get("turns", []) if not turn.get("error")]
        ),
        "candidate_intent": summarize_intent(
            [turn for _, new in paired for turn in new.get("turns", []) if not turn.get("error")]
        ),
        "baseline_pass": sum(old["status"] == "PASS" for old, _ in paired),
        "candidate_pass": sum(new["status"] == "PASS" for _, new in paired),
        "improved_cases": gains, "regressed_cases": regressions,
        "baseline_safety": read_json(args.baseline / "summary.json")["safety_counts"],
        "candidate_safety": read_json(args.candidate / "summary.json")["safety_counts"],
        "baseline_model_usage": summarize_model_usage(
            [turn for result in before.values() for turn in result.get("turns", [])]
        ),
        "candidate_model_usage": summarize_model_usage(
            [turn for result in after.values() for turn in result.get("turns", [])]
        ),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def validate():
    tasks = load_tasks()
    print("总任务数", len(tasks))
    for split in SPLITS:
        subset = [task for task in tasks if task.split == split]
        print(split, len(subset), dict(Counter(task.suite for task in subset)),
              "对话轮次", sum(len(task.case.steps) for task in subset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="Validate datasets locally")
    run = commands.add_parser("evaluate", help="Evaluate using the configured model")
    run.add_argument("--split", choices=SPLITS, default="dev")
    run.add_argument("--suite", choices=SUITES, default="all")
    run.add_argument("--case", action="append", help="Evaluate a specific case ID, repeatable")
    run.add_argument("--comfort", choices=("rules", "semantic"), help="Override the semantic comfort proposal switch")
    run.add_argument("--intent-mode", choices=("baseline", "shadow", "active"))
    run.add_argument("--local-semantic", choices=("off", "shadow", "active"))
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument("--pause", type=float, default=1.0)
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--prompt-addon", type=Path)
    reflection = commands.add_parser("reflect", help="Generate a candidate from dev failures")
    reflection.add_argument("--failures", type=Path, required=True)
    reflection.add_argument("--output", type=Path, required=True)
    reflection.add_argument("--seed", type=Path)
    reflection.add_argument("--limit", type=int, default=8)
    comparison = commands.add_parser("compare", help="Compare two paired experiments")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--output", type=Path, help="Save the paired comparison as JSON")
    comparison.add_argument("--allow-code-change", action="store_true",
                            help="Compare versions explicitly; still require identical cases, datasets and model")
    args = parser.parse_args()
    if args.command == "validate":
        validate()
    elif args.command == "evaluate":
        if args.limit < 0:
            parser.error("--limit must be nonnegative")
        evaluate(args)
    elif args.command == "reflect":
        reflect(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
