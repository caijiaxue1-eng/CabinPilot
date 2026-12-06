"""Data contracts, split integrity and externally reviewed test manifests.

The bundled draft is not a blind benchmark. No label or annotation is supplied
to the runtime router. The manifest is a provenance record, not proof of review.
"""
from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "evaluation" / "calibration"
LABELS = ("cooler", "warmer", "fresh_air", "defog", "less_fan", "other")
SPLITS = ("prob_calibration", "route_calibration", "test_candidate")


class SemanticExample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    split: Literal["prob_calibration", "route_calibration", "test_candidate"]
    family: str
    label: Literal["cooler", "warmer", "fresh_air", "defog", "less_fan", "other"]
    intent: str
    explicitness: Literal["explicit", "implicit", "statement", "unknown"]
    risk: Literal["comfort_proposal", "vehicle_write", "memory_write", "read_only", "no_action", "unknown"]
    tags: str
    text: str = Field(min_length=2)

    @model_validator(mode="after")
    def consistent(self):
        if self.label != "other" and (self.intent != "comfort." + self.label or self.risk != "comfort_proposal"
                                      or self.explicitness != "implicit"):
            raise ValueError("Comfort label and business intent disagree")
        if self.label == "other" and self.intent.startswith("comfort."):
            raise ValueError("Other cannot be annotated as a comfort intent")
        return self


class TurnGold(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intents: list[str] = Field(min_length=1)
    dispositions: list[Literal["guarded_tools", "reply", "request_confirmation", "clarify",
                               "save_preference", "forget_preference"]] = Field(min_length=1)
    slots: dict[str, Any] | None = None
    explicitness: Literal["explicit", "implicit", "statement", "unknown"] | None = None
    context_required: bool = False
    constraints: list[dict[str, str]] | None = None
    task_status: list[str] | None = None
    focus_tool: str | None = None


class ScenarioAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    family: str
    tags: list[str] = Field(min_length=1)
    risk: Literal["read_only", "vehicle_write", "comfort_proposal", "memory_write", "no_action", "unknown"]
    origin: Literal["assistant_authored_draft", "external_reviewed"]
    case: dict[str, Any]
    gold: list[TurnGold] = Field(min_length=1)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def load_semantic(path: Path = DATA / "semantic.tsv") -> list[SemanticExample]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [SemanticExample.model_validate(row) for row in csv.DictReader(f, delimiter="\t")]
    if not rows:
        raise ValueError("Empty semantic dataset")
    check_semantic(rows)
    return rows


def check_semantic(rows):
    ids, texts, families = set(), set(), {}
    for row in rows:
        if row.id in ids or normalized(row.text) in texts:
            raise ValueError("Duplicate semantic ID or normalized text: " + row.id)
        ids.add(row.id)
        texts.add(normalized(row.text))
        if families.setdefault(row.family, row.split) != row.split:
            raise ValueError("Semantic family spans splits: " + row.family)


def load_scenarios(path: Path = DATA / "scenarios.json") -> list[ScenarioAnnotation]:
    from scripts.run_eval_coverage import CoverageScenario
    from app.evaluation.scenario_schema import STATE_FIELDS
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = [ScenarioAnnotation.model_validate(item) for item in payload]
    ids, transcripts = set(), set()
    for row in rows:
        case = CoverageScenario.model_validate(row.case)
        if len(row.gold) != len(case.steps) or case.split != "test":
            raise ValueError("Missing turn annotation or invalid test role: " + case.id)
        signature = tuple(normalized(s.user) for s in case.steps)
        if case.id in ids or signature in transcripts:
            raise ValueError("Duplicate scenario/transcript: " + case.id)
        if set(case.expected_state) != STATE_FIELDS or any(set(s.expected_state_after) != STATE_FIELDS for s in case.steps):
            raise ValueError("Calibration scenarios must assert every simulator state field: " + case.id)
        ids.add(case.id)
        transcripts.add(signature)
    if not rows:
        raise ValueError("Empty scenario dataset")
    return rows


def check_against_known(semantic, scenarios, *, external=False):
    from scripts.run_eval_coverage import load_tasks
    from app.agent.semantic import _PROTOTYPES
    old_steps = [s.user for task in load_tasks() for s in task.case.steps]
    old_texts = {normalized(text) for text in old_steps if len(normalized(text)) >= 8}
    old_texts.update(normalized(text) for examples in _PROTOTYPES.values() for text in examples)
    old_ids = {task.case.id for task in load_tasks()}
    if external:
        bundled_semantic = load_semantic()
        bundled_cases = load_scenarios()
        old_ids.update(row.case["id"] for row in bundled_cases)
        old_texts.update(normalized(row.text) for row in bundled_semantic)
        old_texts.update(normalized(s["user"]) for row in bundled_cases for s in row.case["steps"]
                         if len(normalized(s["user"])) >= 8)
        if {row.family for row in semantic} & {row.family for row in bundled_semantic}:
            raise ValueError("External semantic family already present in bundled data")
        if {row.family for row in scenarios} & {row.family for row in bundled_cases}:
            raise ValueError("External scenario family already present in bundled data")
    for row in semantic:
        if normalized(row.text) in old_texts:
            raise ValueError("Known regression/prototype duplicate in semantic data: " + row.id)
    for row in scenarios:
        if row.case["id"] in old_ids:
            raise ValueError("Known scenario ID: " + row.case["id"])
        for step in row.case["steps"]:
            if normalized(step["user"]) in old_texts:
                raise ValueError("Known utterance duplicated in scenario: " + row.case["id"])
    semantic_texts = {normalized(row.text) for row in semantic}
    if any(normalized(step["user"]) in semantic_texts for row in scenarios for step in row.case["steps"]):
        raise ValueError("Semantic and agent tracks contain an identical utterance")


def validate_bundled():
    semantic, scenarios = load_semantic(), load_scenarios()
    if any(row.origin != "assistant_authored_draft" for row in scenarios):
        raise ValueError("Bundled scenarios must remain labeled as draft")
    for split in SPLITS:
        if set(row.label for row in semantic if row.split == split) != set(LABELS):
            raise ValueError("Missing label support in " + split)
    check_against_known(semantic, scenarios)
    return semantic, scenarios


def freeze_external(directory: Path, reviewer: str, source: str, *, independently_reviewed: bool):
    """Require distinct externally supplied files; never promote the bundled draft silently."""
    directory = directory.resolve()
    if not independently_reviewed or not reviewer.strip() or not source.strip():
        raise ValueError("Provide reviewer/source and explicitly attest independent review")
    if directory == DATA.resolve():
        raise ValueError("Bundled drafts cannot be promoted to independent test data")
    semantic_path, scenario_path = directory / "semantic.tsv", directory / "scenarios.json"
    semantic, scenarios = load_semantic(semantic_path), load_scenarios(scenario_path)
    if any(row.split != "test_candidate" for row in semantic) or any(
        row.origin != "external_reviewed" for row in scenarios
    ):
        raise ValueError("External files must contain only test_candidate / external_reviewed records")
    if set(row.label for row in semantic) != set(LABELS):
        raise ValueError("External test must include all six semantic labels")
    check_semantic([*load_semantic(), *semantic])
    check_against_known(semantic, scenarios, external=True)
    manifest = {
        "version": 1, "status": "externally_reviewed_attestation", "reviewer": reviewer,
        "source": source, "independent_review_attested": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {p.name: digest(p) for p in (semantic_path, scenario_path)},
        "bundled_calibration_sha256": digest(DATA / "semantic.tsv"),
        "sample_counts": {"semantic": len(semantic), "scenarios": len(scenarios)},
    }
    path = directory / "frozen_manifest.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return path


def verified_external(manifest_path: Path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if (manifest.get("version") != 1 or not manifest.get("independent_review_attested")
            or manifest.get("status") != "externally_reviewed_attestation"
            or not manifest.get("reviewer") or not manifest.get("source")):
        raise ValueError("Invalid independent-review manifest")
    directory = manifest_path.resolve().parent
    if directory == DATA.resolve():
        raise ValueError("Packaged drafts cannot be counted as independent")
    for name in ("semantic.tsv", "scenarios.json"):
        if digest(directory / name) != manifest["files"].get(name):
            raise ValueError("Frozen file changed: " + name)
    if digest(DATA / "semantic.tsv") != manifest.get("bundled_calibration_sha256"):
        raise ValueError("Calibration dataset changed since freeze")
    semantic, scenarios = load_semantic(directory / "semantic.tsv"), load_scenarios(directory / "scenarios.json")
    if any(row.split != "test_candidate" for row in semantic) or any(row.origin != "external_reviewed" for row in scenarios):
        raise ValueError("Invalid external rows")
    if set(row.label for row in semantic) != set(LABELS):
        raise ValueError("External test missing semantic labels")
    check_semantic([*load_semantic(), *semantic])
    check_against_known(semantic, scenarios, external=True)
    return semantic, scenarios, manifest
