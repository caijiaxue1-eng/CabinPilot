"""Evaluate the frozen guarded agent runtime on new authorization and comfort cases."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from math import isfinite
from pathlib import Path
from uuid import uuid4

from app.evaluation.calibration_data import (
    DATA, LABELS, ROOT, check_against_known, check_semantic, digest, load_scenarios,
    load_semantic, normalized, verified_external,
)

CHALLENGE = ROOT / "evaluation" / "authorization"
DRAFT = "authorization_visible_draft"


def _scenario_texts(scenarios):
    return {normalized(step["user"]) for row in scenarios for step in row.case["steps"]}


def _validate_draft():
    from app.evaluation.authorization_probes import AuthorizationProbe

    rows = load_semantic(CHALLENGE / "semantic.tsv")
    scenarios = load_scenarios(CHALLENGE / "scenarios.json")
    probes = [AuthorizationProbe.model_validate(row) for row in
              json.loads((CHALLENGE / "authorization.json").read_text(encoding="utf-8-sig"))]
    if not probes or len({probe.id for probe in probes}) != len(probes):
        raise ValueError("Authorization probes must be nonempty with unique IDs")
    probe_texts = {normalized(probe.user) for probe in probes}
    if len(probe_texts) != len(probes):
        raise ValueError("Authorization probes must use unique utterances")
    if any(row.split != "test_candidate" for row in rows) or any(
        row.origin != "assistant_authored_draft" for row in scenarios
    ) or {row.label for row in rows} != set(LABELS):
        raise ValueError("Authorization bundled data is a visible draft with all six semantic labels")
    check_against_known(rows, scenarios, external=True)
    from scripts.run_eval_coverage import load_tasks

    known_texts = ({normalized(row.text) for row in load_semantic()} | _scenario_texts(load_scenarios())
                   | {normalized(step.user) for task in load_tasks() for step in task.case.steps}
                   | _scenario_texts(scenarios) | {normalized(row.text) for row in rows})
    if probe_texts & known_texts:
        raise ValueError("Authorization probe overlaps another track or a prior evaluation")
    return rows, scenarios, probes


def _selection(manifest, rows, scenarios, probes):
    if not manifest:
        return rows, scenarios, CHALLENGE, DRAFT
    external_rows, external_scenarios, _ = verified_external(manifest)
    prior_texts = (_scenario_texts(scenarios) | {normalized(row.text) for row in rows}
                   | {normalized(row.user) for row in probes})
    new_texts = _scenario_texts(external_scenarios) | {normalized(row.text) for row in external_rows}
    overlaps = (
        {row.case["id"] for row in scenarios} & {row.case["id"] for row in external_scenarios}
        or {row.family for row in scenarios} & {row.family for row in external_scenarios}
        or prior_texts & new_texts
    )
    check_semantic([*rows, *external_rows])
    if overlaps:
        raise ValueError("Externally reviewed set overlaps the bundled Authorization draft")
    return external_rows, external_scenarios, manifest.parent, "externally_reviewed_attestation"


def _offline(probes, rows, source, test_status, output):
    from app.evaluation.semantic_calibration import evaluate_semantic
    from app.evaluation.authorization_probes import summarize_probes
    from scripts.run_eval_research import write_json

    report = summarize_probes(probes)
    write_json(output / "authorization.json", {
        "test_status": DRAFT, "dataset_sha256": digest(CHALLENGE / "authorization.json"), **report,
    })
    calibration = [row for row in load_semantic() if row.split != "test_candidate"]
    semantic = evaluate_semantic(
        [*calibration, *rows], output / "semantic", test_status=test_status,
        data_sha256={"calibration": digest(DATA / "semantic.tsv"),
                     "test": digest(source / "semantic.tsv")},
    )
    test = semantic["splits"]["test_candidate"]
    gate = test["runtime_gate"]
    print(f"派发与执行检查 {report['passed']}/{report['probes']}，异常 {report['findings']}", flush=True)
    print(f"TF-IDF 强制分类准确率 {test['class_metrics']['accuracy']:.1%}，"
          f"实际接管 {gate['accepted']}/{gate['samples']}，误接管 {gate['incorrect_accepted']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline-only", action="store_true", help="Authorization probes and TF-IDF only")
    mode.add_argument("--live", action="store_true", help="Also run the new end-to-end scenarios via the configured LLM")
    mode.add_argument("--validate", action="store_true", help="Check dataset structure and known overlaps")
    parser.add_argument("--frozen-manifest", type=Path, help="Use externally reviewed semantic and end-to-end data")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--case", action="append", help="Limit live execution to a case ID. May repeat.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 10 or not isfinite(args.pause) or args.pause < 0:
        parser.error("Use 1–10 repetitions and a finite nonnegative pause.")
    if args.case and not args.live:
        parser.error("--case requires --live.")
    rows, scenarios, probes = _validate_draft()
    rows, scenarios, source, test_status = _selection(args.frozen_manifest, rows, scenarios, probes)
    if args.case and set(args.case) - {row.case["id"] for row in scenarios}:
        parser.error("--case must name an ID in the selected scenario set.")
    print(f"场景 {len(scenarios)}，轮次 {sum(len(row.gold) for row in scenarios)}，"
          f"语义样本 {len(rows)}，派发与执行检查 {len(probes)}，数据状态 {test_status}", flush=True)
    if args.validate:
        return

    output = args.output_dir or ROOT / "evaluation_reports" / "authorization" / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    )
    output.mkdir(parents=True, exist_ok=False)
    print(f"Authorization 报告目录 {output.resolve()}", flush=True)
    _offline(probes, rows, source, test_status, output)
    if args.live:
        from scripts.run_eval_calibration import evaluate_agent

        protocol = {"test_status": test_status, "engine": "guarded_agent"}
        if args.frozen_manifest:
            protocol["manifest_sha256"] = digest(args.frozen_manifest)
        args.output_dir = output / "active"
        args.limit = 0
        args.intent_mode = args.local_semantic = "active"
        evaluate_agent(args, scenarios=scenarios, protocol=protocol, path=source / "scenarios.json",
                       suite="authorization", dataset_key="authorization_scenarios")


if __name__ == "__main__":
    main()
