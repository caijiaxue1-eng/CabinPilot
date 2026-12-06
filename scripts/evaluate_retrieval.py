"""Run Retrieval on a local encoder or replay a saved Intent report."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from app.agent.embedding_shadow import load_embedding_shadow
from app.evaluation.calibration_data import ROOT
from app.evaluation.intent_suite import PROTOTYPES
from app.evaluation.retrieval_suite import evaluate, load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--validate", action="store_true")
    modes.add_argument("--baseline-only", action="store_true")
    modes.add_argument("--model-dir", type=Path, help="Use local BGE weights to score old and new samples")
    modes.add_argument("--replay-report", type=Path, help="Intent report ZIP or report directory")
    parser.add_argument("--risk-budget", type=float, default=.05)
    parser.add_argument("--min-accepted", type=int, default=10)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 0 <= args.risk_budget < 1 or args.min_accepted < 1:
        parser.error("Risk budget must be in [0, 1) and the minimum accepted count must be positive.")
    legacy, fresh, hashes, challenge = load_data()
    print(f"Intent 校准 {sum(row.split != 'test_candidate' for row in legacy)} 条，"
          f"原测试 {sum(row.split == 'test_candidate' for row in legacy)} 条，"
          f"Retrieval 新增挑战 {len(fresh)} 条", flush=True)
    if args.validate:
        return
    directory = args.output_dir or ROOT / "evaluation_reports" / "retrieval" / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    )
    model = (load_embedding_shadow(str(args.model_dir.expanduser().resolve()), prototypes=PROTOTYPES)
             if args.model_dir else None)
    report = evaluate(legacy, fresh, hashes, challenge, embedding=model, replay=args.replay_report, output=directory,
                      budget=args.risk_budget, min_accepted=args.min_accepted)
    for name, variants in report["backends"].items():
        base, combined = variants["raw_baseline"], variants["combined"]
        for cohort, proposed in combined["tests"].items():
            before = base["tests"][cohort]
            original, gate = before["proposal_gate"], proposed["proposal_gate"]
            print(f"{name} {cohort}，放行 {original['accepted']} → {gate['accepted']}/{gate['samples']}，"
                  f"错误 {original['incorrect_accepted']} → {gate['incorrect_accepted']}，"
                  f"加风误判成减风 {before['fan_direction']['more_as_less']} → "
                  f"{proposed['fan_direction']['more_as_less']}", flush=True)
    print(f"Retrieval 报告目录 {directory.resolve()}", flush=True)


if __name__ == "__main__":
    main()
