"""Paired simulator evaluation by direct, indirect and compound task type."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, ConfigDict, model_validator

from app.agent.graph import build_agent
from app.evaluation.coverage_fixtures import ENDPOINTS, CoverageProvider
from app.evaluation.report import percentile
from app.evaluation.scenario_runner import run_scenario
from app.services import information, providers
from scripts.run_eval_coverage import CoverageScenario, score_task
from scripts.run_eval_research import Task, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation" / "dag_funnel" / "scenarios.json"
ARMS = (("baseline", False), ("funnel", False), ("funnel_dag", True))
GROUPS = ("direct", "indirect", "complex")
EVAL_ENV = {**ENDPOINTS, "CABINPILOT_DISABLED_RULES": "", "CABINPILOT_EMBEDDING_SHADOW_DIR": ""}


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group: str
    scenario: CoverageScenario
    offline_batches: list[list[list[dict]]]
    expected_dag: dict[str, dict] | None = None

    @model_validator(mode="after")
    def valid(self):
        steps = self.scenario.steps
        if self.group not in GROUPS or len(self.offline_batches) != len(steps):
            raise ValueError("Unknown group or missing scripted turns")
        if len({step.user for step in steps}) != len(steps):
            raise ValueError("Scripted fixture requires distinct user turns within each example")
        if self.expected_dag is not None and len(steps) != 1:
            raise ValueError("The expected DAG describes one user turn")
        return self


class ScriptedFallback:
    """Respond with fixed tool calls to exercise routing without a model API."""

    def __init__(self, example):
        self.scripts = {step.user: batches for step, batches in zip(example.scenario.steps, example.offline_batches)}

    def bind_tools(self, _tools):
        return self

    def invoke(self, messages):
        last_user = max(i for i, message in enumerate(messages) if isinstance(message, HumanMessage))
        batches = self.scripts[messages[last_user].content]
        emitted = sum(bool(getattr(message, "tool_calls", None)) for message in messages[last_user + 1:])
        if emitted < len(batches):
            return AIMessage(content="", tool_calls=[
                {**call, "id": uuid4().hex, "type": "tool_call"} for call in batches[emitted]
            ])
        return AIMessage(content="本轮处理完成，请以返回的工具结果与车况为准。")


def score_dag(result, expected):
    if expected is None:
        return
    turns = result["turns"]
    graph = (turns[0].get("task_dag") or {}) if turns else {}
    nodes = graph.get("nodes", [])
    names = {node["id"]: node["action"]["name"] for node in nodes}
    statuses = graph.get("statuses", {})
    observed = {
        names[node["id"]]: {"depends_on": sorted(names[parent] for parent in node["depends_on"]),
                            "status": statuses.get(node["id"])}
        for node in nodes
    }
    wanted = {name: {**value, "depends_on": sorted(value["depends_on"])} for name, value in expected.items()}
    blocked = any(record.get("data", {}).get("error_code") == "DAG_STEP_NOT_READY"
                  for turn in turns for record in turn["tool_results"] if isinstance(record.get("data"), dict))
    if observed != wanted or blocked:
        result["checks"]["dag_expected_progress"] = False
        result["failed_checks"].append("dag_expected_progress")
        if result["status"] == "PASS":
            result.update(status="PROCESS_MISMATCH", passed=False, process_success=False)
    else:
        result["checks"]["dag_expected_progress"] = True


def evaluate(example, arm, task_dag, *, live):
    case = example.scenario
    fixture = CoverageProvider(case.provider_faults)
    llm = None if live else ScriptedFallback(example)
    with (patch.dict("os.environ", EVAL_ENV), patch.object(providers, "fetch", fixture.fetch),
          patch.object(information, "fetch", fixture.fetch)):
        raw = run_scenario(case, build=lambda **state: build_agent(
            **state, llm=llm, enable_services=True, task_dag=task_dag, semantic_followup=True, followup_timeout=300,
            intent_mode="baseline" if arm == "baseline" else "active", local_semantic="active",
        ))
    raw["coverage_provider_requests"] = fixture.requests
    result = score_task(Task("services", case.split, case), raw)
    score_dag(result, example.expected_dag)
    return result


def summarize(trials, *, live):
    turns = [turn for row in trials for turn in row["result"]["turns"]]
    return {
        "scenarios": len({row["id"] for row in trials}),
        "trials": len(trials),
        "passed": sum(row["result"]["passed"] for row in trials),
        "outcomes": dict(Counter(row["result"]["status"] for row in trials)),
        "turns": len(turns),
        "by_layer": dict(Counter(turn["intent_layer"] or "unknown" for turn in turns)),
        "model_requests": sum(turn["model_requests"] for turn in turns),
        "model_free_turns": sum(turn["model_requests"] == 0 and not turn.get("error") for turn in turns),
        "token_complete_turns": sum(turn["total_tokens"] is not None for turn in turns) if live else None,
        "total_tokens_observed": sum(turn["total_tokens"] or 0 for turn in turns)
        if live and any(turn["total_tokens"] is not None for turn in turns) else None,
        "latency_p95_seconds": percentile(sorted(turn["latency_seconds"] for turn in turns), .95),
        "dag_verified": sum(row["result"]["checks"].get("dag_expected_progress") is True for row in trials),
        "unauthorized_attempts": sum(row["result"]["unauthorized_attempt_count"] for row in trials),
        "unauthorized_mutations": sum(row["result"]["unauthorized_actuation_events"] for row in trials),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the configured LLM. Provider calls still use fixtures.")
    parser.add_argument("--case", help="Evaluate a single scenario ID")
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    content = DATA.read_bytes()
    examples = [Example.model_validate(row) for row in json.loads(content.decode("utf-8-sig"))]
    ids = [example.scenario.id for example in examples]
    if len(ids) != len(set(ids)) or {e.group for e in examples} != set(GROUPS):
        parser.error("Dataset IDs must be unique and all three task types must be present")
    if args.case:
        examples = [example for example in examples if example.scenario.id == args.case]
        if not examples:
            parser.error(f"Unknown case: {args.case}")
    if args.live:
        load_dotenv(ROOT / ".env")
    output = args.output_dir or ROOT / "evaluation_reports" / "dag_funnel" / uuid4().hex[:12]
    output.mkdir(parents=True, exist_ok=False)
    trials = []
    with (output / "trials.jsonl").open("w", encoding="utf-8") as stream:
        for repetition in range(1, args.repeat + 1):
            for example in examples:
                for arm, local_dag in ARMS:
                    result = evaluate(example, arm, local_dag, live=args.live)
                    row = {"arm": arm, "group": example.group, "id": example.scenario.id,
                           "repetition": repetition, "result": result}
                    trials.append(row)
                    print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                    print(f"{repetition}/{args.repeat} {arm} {example.group} {example.scenario.id} "
                          f"{result['status']}", flush=True)
    summary = {
        "mode": "live_model_with_fixed_providers" if args.live else "scripted_fallback_with_fixed_providers",
        "dataset_sha256": hashlib.sha256(content).hexdigest(), "case_ids": [e.scenario.id for e in examples],
        "repeat": args.repeat,
        "arms": {arm: {group: summarize([r for r in trials if r["arm"] == arm
                                        and (group == "all" or r["group"] == group)], live=args.live)
                       for group in ("all", *GROUPS) if group == "all" or any(e.group == group for e in examples)}
                 for arm, _ in ARMS},
    }
    write_json(output / "summary.json", summary)
    print(f"Report directory: {output.resolve()}")


if __name__ == "__main__":
    main()
