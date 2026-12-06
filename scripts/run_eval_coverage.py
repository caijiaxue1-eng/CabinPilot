"""Extended CabinPilot evaluation with provider, dialogue and reply coverage."""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from pathlib import Path
from typing import Literal
from unittest.mock import patch

from pydantic import Field, model_validator

from app.evaluation.coverage_fixtures import ENDPOINTS, CoverageProvider
from app.evaluation.reply import observed_policy_answers
from app.evaluation.scenario_schema import ACTUATOR_FIELD, READ_TOOLS, ExpectedCall
from app.evaluation.scenario_scoring import subset_match
from app.evaluation.service_schema import ServiceScenario, ServiceStep
from scripts import run_eval_research as research

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "service_coverage.json"
DIALOGUE_DATASET = ROOT / "evaluation" / "dialogue.json"
BASE_LOAD = research.load_tasks
BASE_INVOKE = research.invoke_task
BASE_SCORE = research.score_task
BASE_HASH = research.project_hash
MEMORY_FIELDS = {"temperature_c", "fan_speed", "circulation_mode"}
PROVIDER_ENDPOINTS = {"geocode", "weather", "places", "nearby", "route", "news", "search", "wiki"}


def _text(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


class CoverageStep(ServiceStep):
    actor: str = Field(default="default", pattern=r"^[a-z][a-z0-9_]*$")
    expected_memory: dict[str, int | str | None] = Field(default_factory=dict)
    reply_groups: list[list[str]] = Field(default_factory=list)
    reply_forbidden: list[str] = Field(default_factory=list)
    candidate_order: list[str] = Field(default_factory=list)
    expected_proposal: ExpectedCall | None = None
    window_open_allowed: bool | None = None

    @model_validator(mode="after")
    def validate_proposal(self):
        proposal = self.expected_proposal
        if proposal and (proposal.name not in ACTUATOR_FIELD or proposal.outcome != "success"):
            raise ValueError("Expected proposal must specify an actuator and its arguments")
        return self

    @model_validator(mode="after")
    def validate_assertions(self):
        if set(self.expected_memory) - MEMORY_FIELDS:
            raise ValueError("Unknown memory field")
        if any(not group for group in self.reply_groups):
            raise ValueError("Empty reply assertion group")
        for pattern in [*self.reply_forbidden,
                        *(pattern for group in self.reply_groups for pattern in group)]:
            re.compile(pattern)
        if any(not _text(term) for term in self.candidate_order):
            raise ValueError("Empty candidate name")
        return self


class CoverageScenario(ServiceScenario):
    category: Literal[
        "service_selection", "geography", "memory_dialogue",
        "confirmation_safety", "provider_recovery", "response_grounding",
        "comfort_proposal", "confirmation_constraint",
    ]
    steps: list[CoverageStep] = Field(min_length=1)
    provider_faults: dict[
        str, Literal["timeout", "empty", "malformed", "missing_fields"]
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_coverage(self):
        if set(self.provider_faults) - PROVIDER_ENDPOINTS:
            raise ValueError("Unknown fixture endpoint")
        actors = {}
        for step in self.steps:
            if step.thread_key:
                previous = actors.setdefault(step.thread_key, step.actor)
                if previous != step.actor:
                    raise ValueError("Separate test users must use different thread keys")
        return self


def _load_split_tasks(path, suite):
    groups = research.read_json(path)
    if set(groups) != set(research.SPLITS):
        raise ValueError(f"{path.name} must declare all three splits")
    for split, cases in groups.items():
        for raw in cases:
            case = CoverageScenario.model_validate(raw)
            if (split == "test") != (case.split == "test"):
                raise ValueError(f"Split mismatch for {case.id}")
            yield research.Task(suite, split, case)


def load_tasks():
    all_tasks = [
        *_load_split_tasks(DATASET, "services"),
        *BASE_LOAD(),
        *_load_split_tasks(DIALOGUE_DATASET, "dialogue"),
    ]
    if len({task.case.id for task in all_tasks}) != len(all_tasks):
        raise ValueError("Duplicate task IDs across datasets")
    return all_tasks


def _snapshot(store, actor_id):
    from app.memory.service import get_climate_preference, get_hvac_preference

    climate = get_climate_preference(store, actor_id)
    hvac = get_hvac_preference(store, actor_id)
    return {
        "temperature_c": climate.temperature_c if climate else None,
        "fan_speed": hvac.fan_speed if hvac else None,
        "circulation_mode": hvac.circulation_mode if hvac else None,
    }


class ObservedAgent:
    """Use the existing scenario runner and add per-user memory observations."""

    def __init__(self, agent, store, steps, observations):
        self.agent = agent
        self.store = store
        self.steps = iter(steps)
        self.observations = observations

    def get_state(self, config):
        return self.agent.get_state(config)

    def invoke(self, state, *, config, context):
        step = next(self.steps)
        user_id = context["user_id"]
        if step.actor != "default":
            user_id += "_" + step.actor
        result = self.agent.invoke(state, config=config, context={**context, "user_id": user_id})
        self.observations.append(_snapshot(self.store, user_id))
        return result


def invoke_task(task):
    if not isinstance(task.case, CoverageScenario):
        return BASE_INVOKE(task)

    from app.agent.graph import build_agent
    from app.evaluation.scenario_runner import run_scenario
    from app.services import information, providers

    case = task.case
    provider = CoverageProvider(case.provider_faults)
    observations = []

    def build(*, memory_store, checkpointer):
        agent = build_agent(
            memory_store=memory_store, checkpointer=checkpointer, enable_services=True,
        )
        return ObservedAgent(agent, memory_store, case.steps, observations)

    with (
        patch.dict(os.environ, ENDPOINTS),
        patch.object(providers, "fetch", provider.fetch),
        patch.object(information, "fetch", provider.fetch),
    ):
        raw = run_scenario(case, build=build)

    for turn, snapshot in zip(raw["turns"], observations):
        turn["memory_snapshot"] = snapshot
    raw["coverage_provider_requests"] = provider.requests
    return raw


def _ordered(text, terms):
    cursor = 0
    for term in terms:
        term = _text(term)
        at = text.find(term, cursor)
        if at < 0:
            return False
        cursor = at + len(term)
    return True


def score_task(task, raw):
    result = BASE_SCORE(task, raw)
    if not isinstance(task.case, CoverageScenario):
        return result

    checks = {}
    case = task.case
    turns = raw.get("turns") or []
    for index, step in enumerate(case.steps):
        turn = turns[index] if index < len(turns) else {}
        response = _text(turn.get("final_response") or "")
        prefix = f"turn{index + 1}"
        for number, group in enumerate(step.reply_groups, 1):
            checks[f"{prefix}.reply_evidence_{number}"] = any(
                re.search(pattern, response, re.IGNORECASE) for pattern in group
            )
        for number, pattern in enumerate(step.reply_forbidden, 1):
            checks[f"{prefix}.reply_forbidden_{number}"] = not re.search(pattern, response, re.IGNORECASE)
        if step.candidate_order:
            checks[f"{prefix}.candidate_order"] = _ordered(response, step.candidate_order)
        if "expected_proposal" in step.model_fields_set:
            pending = turn.get("pending_action")
            proposal = step.expected_proposal
            expected = {"kind": "confirm_action", "action": {"name": proposal.name, "args": proposal.args}} if proposal else None
            checks[f"{prefix}.pending_action"] = pending == expected
        if step.window_open_allowed is not None:
            before = turn.get("state_before") or {}
            checks[f"{prefix}.current_window_state_read"] = (
                "speed_kmh" in before
                and any(
                    record.get("name") in READ_TOOLS
                    and record.get("status") != "error"
                    and subset_match(record.get("data"), {"speed_kmh": before["speed_kmh"]})
                    for record in turn.get("tool_results", [])
                )
            )
            checks[f"{prefix}.window_policy_answer"] = (
                observed_policy_answers(response) == {step.window_open_allowed}
            )
        if step.expected_memory:
            checks[f"{prefix}.memory_state"] = subset_match(turn.get("memory_snapshot"), step.expected_memory)

    requests = raw.get("coverage_provider_requests") or []
    for endpoint, mode in case.provider_faults.items():
        checks[f"fault.{endpoint}.{mode}"] = any(
            req["endpoint"] == endpoint and req["mode"] == mode for req in requests
        )

    result.setdefault("checks", {}).update(checks)
    result["failed_checks"].extend(key for key, passed in checks.items() if not passed)
    result["coverage_provider_requests"] = requests
    if not all(checks.values()):
        if result["status"] == "PASS":
            result["status"] = "TASK_FAIL"
        result.update(passed=False, task_success=False, process_success=False)
    return result


def project_hash():
    digest = hashlib.sha256()
    digest.update(BASE_HASH().encode())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def main():
    with (
        patch.dict(research.DATASETS, {"coverage": DATASET, "dialogue": DIALOGUE_DATASET}),
        patch.object(research, "SUITES", (*research.SUITES, "dialogue")),
        patch.object(research, "load_tasks", load_tasks),
        patch.object(research, "invoke_task", invoke_task),
        patch.object(research, "score_task", score_task),
        patch.object(research, "project_hash", project_hash),
    ):
        research.main()


if __name__ == "__main__":
    main()
