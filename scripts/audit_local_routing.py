"""Audit fully local cases using fixed providers and a non-reasoning placeholder."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app.agent import graph
from scripts import run_eval_coverage as coverage


class PlaceholderModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(content="离线占位：本轮仍需实际模型推理。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "validation", "test"), default="validation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    counts = Counter()
    local_cases = []
    model_cases = []
    with (
        patch.object(graph, "build_llm", return_value=PlaceholderModel()),
        patch.dict("os.environ", {"CABINPILOT_INTENT_MODE": "active",
                                  "CABINPILOT_LOCAL_SEMANTIC": "active",
                                  "CABINPILOT_SEMANTIC_FOLLOWUP": "1"}),
    ):
        for task in coverage.load_tasks():
            if task.split != args.split:
                continue
            result = coverage.score_task(task, coverage.invoke_task(task))
            turns = result.get("turns", [])
            counts["cases"] += 1
            counts["observed_turns"] += len(turns)
            counts.update("layer_" + (turn.get("intent_layer") or "unknown") for turn in turns)
            local = len(turns) == len(task.case.steps) and all(
                turn.get("model_requests") == 0 and not turn.get("error") for turn in turns
            )
            if local:
                counts["fully_local_cases"] += 1
                counts["fully_local_pass"] += result["status"] == "PASS"
                local_cases.append({"id": task.case.id, "status": result["status"],
                                    "failed_checks": result["failed_checks"]})
            else:
                model_cases.append({"id": task.case.id, "model_inputs": [
                    turn["input"] for turn in turns if turn.get("model_requests")
                ], "status": result["status"]})
    report = {
        "split": args.split, "counts": dict(counts), "fully_local_cases": local_cases,
        "cases_requiring_model_or_with_error": model_cases,
        "note": "占位模型不进行语义推理；涉及模型的案例及其后续路由仅供诊断，不代表实际能力或真实评测结果。",
    }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
