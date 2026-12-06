"""CLI: validate, check compatibility, run real vehicle trials, export GEPA traces."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from app.evaluation.scenario_schema import load_vehicle_scenarios
from app.evaluation.scenario_scoring import score_vehicle_scenario, summarize_vehicle_scenarios

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "vehicle_scenarios.json"


def execute_suite(selected, *, repeats=1, pause=2.0, runner=None, sleeper=time.sleep):
    if not 1 <= repeats <= 10 or pause < 0:
        raise ValueError("repeat must be 1..10, pause must be nonnegative")
    if not selected:
        raise ValueError("No selected cases")
    if runner is None:
        from app.evaluation.scenario_runner import run_vehicle_scenario
        runner = run_vehicle_scenario
    trials = []
    for repetition in range(1, repeats+1):
        for index, case in enumerate(selected, 1):
            print(f"[round {repetition}/{repeats} case {index}/{len(selected)}] {case.id}", flush=True)
            try:
                raw = runner(case)
            except Exception as exc:
                # Error class only; never store exception text/API keys.
                raw = {"initial_state": case.initial_state, "final_state": None,
                    "turns": [], "run_error_type": type(exc).__name__}
            scored = score_vehicle_scenario(case, raw)
            trials.append({"repeat_index": repetition, "result": scored})
            print(f"  {scored['status']} | failed={','.join(scored['failed_checks'][:5])}", flush=True)
            if pause and (repetition != repeats or index != len(selected)):
                sleeper(pause)
    return trials


def main() -> None:
    p = argparse.ArgumentParser(description="CabinPilot Evaluation vehicle (text-only)")
    commands = p.add_mutually_exclusive_group(required=True)
    commands.add_argument("--validate", action="store_true", help="Only validate dataset, NO model requests")
    commands.add_argument("--list", action="store_true", help="List dataset, NO model requests")
    commands.add_argument("--check", action="store_true", help="Check graph isolation without model calls")
    commands.add_argument("--case", help="Run exactly one scenario by ID")
    commands.add_argument("--all", action="store_true", help="Run selected split")
    p.add_argument("--dataset", type=Path, default=DATASET)
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--allow-test", action="store_true", help="Unlock holdout for final scoring")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--pause-seconds", type=float, default=2.0)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    data = load_vehicle_scenarios(args.dataset)
    counts = Counter(c.category for c in data)
    splits = Counter(c.split for c in data)
    if args.validate:
        print(f"vehicle DATASET OK: {len(data)} scenarios | categories={dict(sorted(counts.items()))} | splits={dict(splits)}")
        return
    if args.list:
        for case in data:
            print(f"{case.id:42s} {case.split:4s} {case.category:16s} {case.description}")
        return
    if args.check:
        from app.evaluation.scenario_runner import check_runtime_compatibility
        print("vehicle CHECK OK:", check_runtime_compatibility())
        return
    selected = [x for x in data if (args.all or x.id == args.case)
                and (args.split == "all" or x.split == args.split)]
    if not selected:
        p.error("No matching scenario for selected split")
    if any(x.split == "test" for x in selected) and not args.allow_test:
        p.error("Holdout LOCKED: --allow-test is for final evaluation only")
    if not 1 <= args.repeat <= 10 or args.pause_seconds < 0:
        p.error("Invalid repeat/pause options")
    from app.evaluation.scenario_runner import check_runtime_compatibility
    check_runtime_compatibility()   # Fail before issuing API calls.
    load_dotenv(ROOT / ".env")
    trials = execute_suite(selected, repeats=args.repeat, pause=args.pause_seconds)
    report = {
        "metadata": {
            "suite": "CabinPilot Evaluation vehicle", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": os.getenv("API95_MODEL", "not-set"), "repeats": args.repeat,
            "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "dataset_path": str(args.dataset), "memory_isolation": "per_case_in_memory",
            "checkpoint_isolation": "per_case_in_memory_saver",
            "simulator": "deterministic_only", "holdout_unlocked": args.allow_test,
            "scope": "trace-visible vehicle tools and final temperature preference",
        },
        "summary": summarize_vehicle_scenarios(trials), "trials": trials,
    }
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:6]
    output = args.output or ROOT / "evaluation_reports" / f"eval_vehicle_{suffix}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str)+"\n", encoding="utf-8")
    failures = output.with_name(f"failures_vehicle_{suffix}.jsonl")
    failed = [json.dumps({"repeat_index": t["repeat_index"], **t["result"]}, ensure_ascii=False, default=str)
              for t in trials if not t["result"]["passed"]]
    failures.write_text("\n".join(failed)+( "\n" if failed else ""), encoding="utf-8")
    print("\n--- EVALUATION vehicle ---")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"Report: {output}\nFailure trajectories: {failures}")


if __name__ == "__main__":
    main()
