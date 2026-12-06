"""Run the Embedding semantic comparison and optional live shadow evaluation."""
from __future__ import annotations

import argparse
import os
from datetime import datetime
from math import isfinite
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from app.agent.embedding_shadow import load_embedding_shadow
from app.evaluation.calibration_data import (
    DATA, LABELS, ROOT, check_against_known, check_semantic, digest, load_scenarios,
    load_semantic, normalized, verified_external,
)
from scripts.evaluate_authorization import CHALLENGE as AUTHORIZATION_DATA

EMBEDDING_DATA = ROOT / "evaluation" / "embedding"


def _select(manifest):
    prior = load_semantic()
    draft = load_semantic(EMBEDDING_DATA / "semantic.tsv")
    authorization = load_semantic(AUTHORIZATION_DATA / "semantic.tsv")
    check_semantic([*prior, *authorization, *draft])
    check_against_known(draft, [], external=True)
    fixture_texts = {normalized(step["user"]) for row in load_scenarios(AUTHORIZATION_DATA / "scenarios.json")
                     for step in row.case["steps"]}
    if (set(row.label for row in draft) != set(LABELS) or
            any(row.split != "test_candidate" or normalized(row.text) in fixture_texts for row in draft)):
        raise ValueError("Embedding challenge must be test-only, include all labels and avoid old scenarios")

    calibration = [row for row in prior if row.split != "test_candidate"]
    if manifest is None:
        return calibration, draft, {
            "status": "visible_assistant_authored_challenge",
            "test": digest(EMBEDDING_DATA / "semantic.tsv"), "calibration": digest(DATA / "semantic.tsv"),
        }
    external, _, _ = verified_external(manifest)
    check_semantic([*prior, *authorization, *draft, *external])
    if any(normalized(row.text) in fixture_texts for row in external):
        raise ValueError("Independent semantic data overlaps a Authorization scenario")
    return calibration, external, {
        "status": "externally_reviewed_attestation",
        "test": digest(manifest.parent / "semantic.tsv"), "calibration": digest(DATA / "semantic.tsv"),
        "manifest": digest(manifest),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--baseline-only", action="store_true", help="Run TF-IDF without installing an encoder")
    mode.add_argument("--model-dir", type=Path, help="Local Sentence Transformers snapshot")
    parser.add_argument("--hybrid", action="store_true", help="Include the runtime 50/50 candidate ranking")
    parser.add_argument("--frozen-manifest", type=Path)
    parser.add_argument("--live-shadow", action="store_true", help="Also observe the published Authorization scenarios using the real API")
    parser.add_argument("--risk-budget", type=float, default=.05)
    parser.add_argument("--min-accepted", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if (args.live_shadow or args.hybrid) and args.model_dir is None:
        parser.error("--live-shadow and --hybrid require --model-dir.")
    if not 0 <= args.risk_budget < 1 or args.min_accepted < 1:
        parser.error("Use a risk budget in [0, 1) and a positive minimum calibration count.")
    if not 1 <= args.repeat <= 10 or not isfinite(args.pause) or args.pause < 0:
        parser.error("Use 1–10 repetitions and a finite nonnegative pause.")

    calibration, test, sources = _select(args.frozen_manifest)
    print(f"校准样本 {len(calibration)}，测试样本 {len(test)}，来源 {sources['status']}", flush=True)
    if args.validate:
        return
    embedding = load_embedding_shadow(str(args.model_dir.resolve())) if args.model_dir else None
    from app.evaluation.embedding_evaluation import evaluate_shadow, summarize_live_shadow

    directory = args.output_dir or ROOT / "evaluation_reports" / "embedding" / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    )
    report = evaluate_shadow([*calibration, *test], embedding=embedding, output=directory,
                             sources=sources, risk_budget=args.risk_budget, min_accepted=args.min_accepted,
                             hybrid=args.hybrid)
    for name, branch in report["backends"].items():
        gate = branch["proposal_gate"]
        print(f"{name} 准确率 {branch['classification']['accuracy']:.1%}，"
              f"离线阈值放行 {gate['accepted']}/{gate['samples']}，错误候选 {gate['incorrect_accepted']}", flush=True)
    print(f"Embedding 报告目录 {directory.resolve()}", flush=True)

    if args.live_shadow:
        from scripts.run_eval_calibration import evaluate_agent

        authorization_scenarios = AUTHORIZATION_DATA / "scenarios.json"
        args.output_dir = directory / "live_shadow"
        args.case, args.limit = None, 0
        args.intent_mode = args.local_semantic = "active"
        protocol = {"test_status": "authorization_visible_draft", "engine": "embedding_shadow",
                    "embedding_sha256": embedding.fingerprint}
        with patch.dict(os.environ, {"CABINPILOT_EMBEDDING_SHADOW_DIR": str(args.model_dir.resolve())}):
            evaluate_agent(args, scenarios=load_scenarios(authorization_scenarios), protocol=protocol, path=authorization_scenarios,
                           suite="embedding_shadow", dataset_key="authorization_scenarios")
        summarize_live_shadow(args.output_dir)


if __name__ == "__main__":
    main()
