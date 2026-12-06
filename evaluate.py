"""Run the existing CabinPilot evaluators with one shared output directory."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRACKS = ("all", "main", "dag")
LLM_SETTINGS = ("API95_KEY", "API95_BASE_URL", "API95_MODEL")


def build_stages(args, output):
    repeats = ["--repeat", str(args.repeat)]
    pause = ["--pause", str(args.pause)]
    stages = []
    if args.live:
        if args.track in {"main", "all"}:
            stages.extend([
                (f"main_{mode}", ["-m", "scripts.run_eval_coverage", "evaluate", "--split", "test",
                                  "--intent-mode", mode, "--comfort", "semantic", "--local-semantic", "active",
                                  *repeats, *pause, "--output-dir", str(output / f"main_{mode}")])
                for mode in ("baseline", "active")
            ])
            stages.append(("main_comparison", [
                "-m", "scripts.run_eval_coverage", "compare", str(output / "main_baseline"),
                str(output / "main_active"), "--output", str(output / "main_comparison.json"),
            ]))
        if args.track == "all":
            stages.extend([
                (f"annotated_{mode}", ["-m", "scripts.run_eval_calibration", "evaluate", "--include-draft",
                                     "--intent-mode", mode, "--local-semantic", "active", *repeats, *pause,
                                     "--output-dir", str(output / f"annotated_{mode}")])
                for mode in ("baseline", "active")
            ])
            stages.append(("annotated_comparison", [
                "-m", "scripts.run_eval_calibration", "compare", str(output / "annotated_baseline"),
                str(output / "annotated_active"), "--output", str(output / "annotated_comparison.json"),
            ]))
            stages.append(("authorization_active", ["-m", "scripts.evaluate_authorization", "--live", *repeats, *pause,
                                             "--output-dir", str(output / "authorization_active")]))
        if args.track in {"dag", "all"}:
            stages.append(("dag_live", ["-m", "scripts.evaluate_dag", "--live", *repeats,
                                         "--output-dir", str(output / "dag_live")]))
        return stages

    if args.track in {"main", "all"}:
        stages.extend([
            ("regression", ["-m", "pytest", "-q"]),
            ("main_data", ["-m", "scripts.run_eval_coverage", "validate"]),
            ("annotated_data", ["-m", "scripts.run_eval_calibration", "validate"]),
            ("authorization", ["-m", "scripts.evaluate_authorization", "--offline-only",
                               "--output-dir", str(output / "authorization")]),
        ])
    if args.track in {"dag", "all"}:
        stages.append(("dag_offline", ["-m", "scripts.evaluate_dag", *repeats,
                                        "--output-dir", str(output / "dag_offline")]))
    if args.bge_report:
        stages.append(("retrieval", ["-m", "scripts.evaluate_reranking", "--bge-report", str(args.bge_report.resolve()),
                                     "--output-dir", str(output / "retrieval")]))
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the model configured in the project's .env")
    parser.add_argument("--track", choices=TRACKS, default="all")
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--bge-report", type=Path, help="Include the saved Retrieval BGE report in offline runs")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.pause) or args.pause < 0:
        parser.error("--pause must be finite and non-negative")
    if args.bge_report and (args.live or not args.bge_report.exists()):
        parser.error("--bge-report requires an offline run and an existing Retrieval ZIP or report directory")
    if not (ROOT / "scripts" / "evaluate_dag.py").is_file():
        parser.error("Run this command from the complete CabinPilot project")
    if args.live:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        missing = [name for name in LLM_SETTINGS if not os.getenv(name)]
        if missing:
            parser.error("Set the model configuration in .env: " + ", ".join(missing))

    output = args.output_dir or ROOT / "evaluation_reports" / "final_eval" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    records = []

    def record_status():
        (output / "stage_status.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    env = {**os.environ, "CABINPILOT_RUN_INTEGRATION": "0", "CABINPILOT_DISABLED_RULES": "",
           "CABINPILOT_EMBEDDING_SHADOW_DIR": "", "CABINPILOT_FOLLOWUP_TIMEOUT_SECONDS": "300",
           "CABINPILOT_INTENT_MODE": "active", "CABINPILOT_LOCAL_SEMANTIC": "active",
           "CABINPILOT_SEMANTIC_FOLLOWUP": "1"}
    if not args.live:
        env["CABINPILOT_BGE_DIR"] = ""
    for name, command in build_stages(args, output):
        print(f"\n=== {name} ===", flush=True)
        entry = {"stage": name, "status": "running"}
        records.append(entry)
        record_status()
        try:
            result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env, check=False)
            entry.update(status="completed" if result.returncode == 0 else "runner_failed",
                         exit_code=result.returncode)
        except KeyboardInterrupt:
            entry.update(status="interrupted", exit_code=130)
        record_status()
        if entry["exit_code"] != 0:
            print(f"Stopped at {name}. Reports: {output}", file=sys.stderr)
            return entry["exit_code"]
    print(f"Report directory: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
