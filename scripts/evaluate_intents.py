"""Evaluate the eight-class comfort taxonomy and compound requests locally."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from app.agent.embedding_shadow import load_embedding_shadow
from app.evaluation.calibration_data import ROOT
from app.evaluation.intent_suite import PROTOTYPES, evaluate, load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--validate", action="store_true")
    modes.add_argument("--baseline-only", action="store_true")
    modes.add_argument("--model-dir", type=Path)
    parser.add_argument("--risk-budget", type=float, default=.05)
    parser.add_argument("--min-accepted", type=int, default=10)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 0 <= args.risk_budget < 1 or args.min_accepted < 1:
        parser.error("Use a budget in [0, 1) and a positive calibration count.")

    singles, compounds, sources = load_data()
    print(f"校准 {sum(row.split != 'test_candidate' for row in singles)} 条，"
          f"单意图测试 {sum(row.split == 'test_candidate' for row in singles)} 条，"
          f"复合测试 {len(compounds)} 条", flush=True)
    if args.validate:
        return
    directory = args.output_dir or ROOT / "evaluation_reports" / "intent" / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    )
    model = load_embedding_shadow(str(args.model_dir.resolve()), prototypes=PROTOTYPES) if args.model_dir else None
    report = evaluate(singles, compounds, sources, embedding=model, output=directory,
                      risk_budget=args.risk_budget, min_accepted=args.min_accepted)
    for name, backend in report["backends"].items():
        gate = backend["proposal_gate"]
        multi = backend["compounds"]
        print(f"{name} 单标签准确率 {backend['classification']['accuracy']:.1%}，"
              f"校准后候选 {gate['accepted']}/{gate['samples']}，误接管 {gate['incorrect_accepted']}，"
              f"复合舒适需求完整找回 {multi['raw_comfort_exact']}/{multi['comfort_samples']}", flush=True)
    print(f"Intent 报告目录 {directory.resolve()}", flush=True)


if __name__ == "__main__":
    main()
