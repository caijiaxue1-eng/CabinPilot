"""Calibration evaluation CLI: offline calibration, draft/frozen evaluation, paired reporting."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from app.evaluation.calibration_data import (
    DATA, ROOT, digest, freeze_external, validate_bundled, verified_external,
)


def fresh_output(prefix):
    return ROOT / "evaluation_reports" / "calibration" / (
        prefix + "_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    )


def selected_data(args):
    bundled_semantic, drafts = validate_bundled()
    if args.frozen_manifest:
        samples, scenarios, manifest = verified_external(args.frozen_manifest)
        rows = [r for r in bundled_semantic if r.split != "test_candidate"] + samples
        protocol = {"test_status": "externally_reviewed_attestation",
                    "manifest_sha256": digest(args.frozen_manifest)}
        path = args.frozen_manifest.parent / "scenarios.json"
        hashes = {"bundled_semantic.tsv": digest(DATA / "semantic.tsv"),
                  "external_semantic.tsv": digest(args.frozen_manifest.parent / "semantic.tsv"),
                  "manifest": digest(args.frozen_manifest)}
    elif args.include_draft:
        rows, scenarios = bundled_semantic, drafts
        protocol = {"test_status": "visible_assistant_authored_draft_not_blind"}
        path = DATA / "scenarios.json"
        hashes = {"bundled_semantic.tsv": digest(DATA / "semantic.tsv")}
    else:
        rows = [r for r in bundled_semantic if r.split != "test_candidate"]
        scenarios, path = [], None
        protocol = {"test_status": "not_evaluated"}
        hashes = {"bundled_semantic.tsv": digest(DATA / "semantic.tsv")}
    return rows, scenarios, protocol, path, hashes


def run_semantic(args):
    from app.evaluation.semantic_calibration import evaluate_semantic
    rows, _, protocol, _, hashes = selected_data(args)
    directory = args.output_dir or fresh_output("semantic")
    summary = evaluate_semantic(rows, directory, risk_budget=args.risk_budget, min_accepted=args.min_accepted,
                                alpha=args.alpha, test_status=protocol["test_status"], data_sha256=hashes)
    for split, result in summary["splits"].items():
        print(split, "samples", result["class_metrics"]["samples"],
              "accuracy", result["class_metrics"]["accuracy"], "runtime_accepted", result["runtime_gate"]["accepted"],
              "experimental_accepted", result["experimental_gate"]["accepted"])
    print("阈值拟合:", json.dumps(summary["route_threshold"], ensure_ascii=False))
    print("报告目录", directory)


def run_agent(args):
    _, scenarios, protocol, path, _ = selected_data(args)
    evaluate_agent(args, scenarios=scenarios, protocol=protocol, path=path)


def evaluate_agent(args, *, scenarios, protocol, path, suite="calibration", dataset_key="annotated_scenarios"):
    from scripts import run_eval_coverage as coverage, run_eval_research as research
    from app.evaluation.annotated_scoring import annotate, summarize_run
    if not scenarios:
        raise SystemExit("Specify --include-draft for development, or --frozen-manifest for external test")
    annotations = {item.case["id"]: item for item in scenarios}
    tasks = [research.Task(suite, "test", coverage.CoverageScenario.model_validate(item.case))
             for item in scenarios]
    protocol = {"suite": suite, **protocol, "scenario_sha256": digest(path),
                "independent_of_development_is_attestation_only": True}
    def score(task, raw):
        return annotate(coverage.score_task(task, raw), annotations[task.case.id])

    directory = args.output_dir or fresh_output(args.intent_mode)
    runner_args = argparse.Namespace(
        split="test", suite=suite, case=args.case, limit=args.limit,
        repeat=args.repeat, pause=args.pause, prompt_addon=None,
        comfort="semantic", intent_mode=args.intent_mode, local_semantic=args.local_semantic,
        output_dir=directory, benchmark_protocol=protocol,
    )
    # Same real Agent and fixtures as the regression runner. Gold labels are only used in score().
    with (
        patch.object(research, "load_tasks", lambda: tasks),
        patch.object(research, "invoke_task", coverage.invoke_task),
        patch.object(research, "score_task", score),
        patch.object(research, "DATASETS", {dataset_key: path}),
        patch.object(research, "project_hash", lambda: hashlib.sha256(
            (coverage.project_hash() + digest(Path(__file__))).encode()).hexdigest()),
    ):
        research.evaluate(runner_args)
    summarize_run(directory)
    print("标注指标:", directory / "annotation_metrics.json")


def add_selection(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--include-draft", action="store_true", help="Visible assistant-authored draft, NOT blind")
    group.add_argument("--frozen-manifest", type=Path, help="Independently reviewed external data manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("validate")
    semantic = subs.add_parser("semantic")
    add_selection(semantic)
    semantic.add_argument("--output-dir", type=Path)
    semantic.add_argument("--risk-budget", type=float, default=.05)
    semantic.add_argument("--min-accepted", type=int, default=10)
    semantic.add_argument("--alpha", type=float, default=.1)
    evaluate = subs.add_parser("evaluate")
    add_selection(evaluate)
    evaluate.add_argument("--intent-mode", choices=("active", "baseline", "shadow"), default="active")
    evaluate.add_argument("--local-semantic", choices=("active", "off", "shadow"), default="active")
    evaluate.add_argument("--output-dir", type=Path)
    evaluate.add_argument("--repeat", type=int, default=1)
    evaluate.add_argument("--pause", type=float, default=1)
    evaluate.add_argument("--limit", type=int, default=0)
    evaluate.add_argument("--case", action="append")
    freeze = subs.add_parser("freeze")
    freeze.add_argument("directory", type=Path)
    freeze.add_argument("--reviewer", required=True)
    freeze.add_argument("--source", required=True)
    freeze.add_argument("--independently-reviewed", action="store_true")
    summary = subs.add_parser("summarize")
    summary.add_argument("run_dir", type=Path)
    compare = subs.add_parser("compare")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--allow-code-change", action="store_true")
    args = parser.parse_args()
    if args.command == "validate":
        samples, cases = validate_bundled()
        print("语义样本", dict(Counter(r.split for r in samples)))
        print("可见候选场景", len(cases), "轮次", sum(len(r.gold) for r in cases))
        print("数据状态: assistant-authored draft, not independent blind test")
    elif args.command == "semantic":
        run_semantic(args)
    elif args.command == "evaluate":
        if args.limit < 0:
            parser.error("--limit must be nonnegative")
        run_agent(args)
    elif args.command == "freeze":
        print(freeze_external(args.directory, args.reviewer, args.source,
                              independently_reviewed=args.independently_reviewed))
    elif args.command == "summarize":
        from app.evaluation.annotated_scoring import summarize_run
        print(json.dumps(summarize_run(args.run_dir), ensure_ascii=False, indent=2))
    else:
        from app.evaluation.annotated_scoring import compare_runs
        report = compare_runs(args.baseline, args.candidate, args.output, allow_code_change=args.allow_code_change)
        print(json.dumps(report["paired_statistics"], ensure_ascii=False, indent=2))
        print("报告", args.output)


if __name__ == "__main__":
    main()
