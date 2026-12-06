"""Compare expanded cabin needs offline without placing any pending actions."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agent.dialogue import begin_dialogue
from app.agent.router import route_turn
from app.agent.semantic import _PROTOTYPES, diagnose
from app.evaluation.calibration_data import (
    ROOT, SPLITS, check_against_known, check_semantic, digest, load_semantic, normalized,
)
from app.evaluation.metrics import accepts_threshold, class_metrics, distribution, fit_temperature, ratio, risk_curve
from app.evaluation.embedding_evaluation import _csv, _measure, _threshold
from app.evaluation.report import percentile
from app.evaluation.scenario_schema import _StateValueContract
from app.safety.authorization import can_suggest_comfort
from app.safety.confirmation import propose_comfort_followup
from scripts.run_eval_research import write_json

DATA = ROOT / "evaluation" / "intent"
PROTOTYPES = (
    *((label, texts) for label, texts in _PROTOTYPES.items() if label != "other"),
    ("more_fan", ("座舱里出风太弱了", "风量不够几乎感觉不到风", "风口像没在送风", "鼓风机的风劲小得可怜")),
    ("isolate_outside_air", ("窗外的尾气味往车里窜", "外边烟味一阵阵钻进座舱", "车外施工扬尘正灌进来", "车前卡车的柴油味被吸进车内")),
    ("other", (*_PROTOTYPES["other"], "后挡玻璃起雾了", "只是转述那句车里太热了",
               "别加大风量我喜欢这样", "想问一下外面怎么有那么多烟", "玻璃的水雾已经散掉了")),
)
LABELS = tuple(label for label, _ in PROTOTYPES)
REFERENCE = _StateValueContract().model_dump()
OTHER_SUBTYPES = {
    "explicit_command", "negation_or_keep", "reported_or_quoted", "query_or_service",
    "conditional", "unsupported", "resolved_or_neutral", "session_or_preference", "incomplete",
}
_REAR_GLASS = re.compile(r"(?:后挡|后窗|后风挡|车尾玻璃).{0,12}(?:雾|霜|水汽)")
_SEAT_VENT = re.compile(r"座椅(?:的)?(?:通风|风扇)")
_REPORTED = re.compile(r"只是转述|替别人转述|逐字记录|仅供引用|我听别人说")
_COMPOUND_BOUNDARY = re.compile(r"[，,；;。！？!?]+|而且|并且|同时|另外")
_CONFLICTING_NEEDS = (
    {"fresh_air", "isolate_outside_air"}, {"cooler", "warmer"}, {"more_fan", "less_fan"},
)


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    split: str
    family: str
    label: str
    subtype: str = ""
    text: str = Field(min_length=2)

    @model_validator(mode="after")
    def check_labels(self):
        if self.label not in LABELS or self.split not in SPLITS:
            raise ValueError("Unknown Intent label or split")
        if self.label == "other" and self.subtype not in OTHER_SUBTYPES | {""}:
            raise ValueError("Unknown non-comfort subtype")
        if self.label != "other" and self.subtype:
            raise ValueError("Non-comfort subtypes apply to other only")
        return self


class Compound(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    text: str = Field(min_length=2)
    labels: list[str]
    subtype: str = ""

    @property
    def family(self):
        return self.id

    @model_validator(mode="after")
    def check_labels(self):
        if len(set(self.labels)) != len(self.labels) or set(self.labels) - (set(LABELS) - {"other"}):
            raise ValueError("Invalid compound labels")
        if not self.labels and self.subtype not in OTHER_SUBTYPES:
            raise ValueError("Non-comfort compounds need a subtype")
        if self.labels and self.subtype:
            raise ValueError("Comfort compounds have no non-comfort subtype")
        return self


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load_data():
    calibration = load_semantic()
    authorization = load_semantic(ROOT / "evaluation/authorization/semantic.tsv")
    embedding = load_semantic(ROOT / "evaluation/embedding/semantic.tsv")
    subtype_path = DATA / "non_comfort_subtypes.tsv"
    subtype_rows = _read(subtype_path)
    subtypes = {row["id"]: row["subtype"] for row in subtype_rows}
    if (len(subtypes) != len(subtype_rows) or set(subtypes) != {row.id for row in embedding if row.label == "other"}
            or set(subtypes.values()) - OTHER_SUBTYPES):
        raise ValueError("Embedding non-comfort annotations do not cover the dataset")
    legacy = [
        Example(id=row.id, split=row.split, family=row.family, label=row.label, text=row.text,
                subtype=subtypes.get(row.id, ""))
        for row in [*(r for r in calibration if r.split != "test_candidate"), *embedding]
    ]
    singles_path, compound_path = DATA / "semantic.tsv", DATA / "compounds.json"
    added = [Example.model_validate(row) for row in _read(singles_path)]
    compounds = [Compound.model_validate(row) for row in json.loads(compound_path.read_text(encoding="utf-8-sig"))]
    check_semantic([*calibration, *authorization, *embedding, *added])
    check_against_known(added, [], external=True)
    for split in SPLITS:
        if set(row.label for row in [*legacy, *added] if row.split == split) != set(LABELS):
            raise ValueError(f"Intent split lacks label support: {split}")
    test = [row for row in [*legacy, *added] if row.split == "test_candidate"]
    if any(row.label == "other" and not row.subtype for row in test):
        raise ValueError("Intent test negatives need subtype annotations")
    if (not compounds or len({row.id for row in compounds}) != len(compounds) or
            len({normalized(row.text) for row in compounds}) != len(compounds)):
        raise ValueError("Empty compound track or duplicate compound sample")
    if {row.id for row in compounds} & {row.id for row in [*legacy, *added]}:
        raise ValueError("Compound ID overlaps the single-label dataset")
    check_against_known(compounds, [], external=True)
    known = {normalized(row.text) for row in [*calibration, *authorization, *embedding, *added]}
    prototypes = {normalized(text) for _, texts in PROTOTYPES for text in texts}
    if known & prototypes or any(normalized(row.text) in known | prototypes for row in compounds):
        raise ValueError("Text overlaps between prototypes, compounds or single-label datasets")
    sources = {path.relative_to(ROOT).as_posix(): digest(path) for path in (
        ROOT / "evaluation/calibration/semantic.tsv", ROOT / "evaluation/embedding/semantic.tsv",
        subtype_path, singles_path, compound_path,
    )}
    sources["prototype_sha256"] = hashlib.sha256(json.dumps(PROTOTYPES, ensure_ascii=False).encode()).hexdigest()
    return [*legacy, *added], compounds, sources


def shadow_action(label, reference):
    """Build an inert proposal for comparison using the simulator's state vocabulary."""
    if label == "more_fan":
        level = reference["fan_speed"]
        return {"name": "set_fan_speed", "args": {"level": level + 1}} if level < 5 else None
    if label == "isolate_outside_air":
        if reference["windows_open"]:
            return {"name": "set_windows", "args": {"is_open": False}}
        if reference["circulation_mode"] == "outer":
            return {"name": "set_air_circulation", "args": {"mode": "inner"}}
        return None
    proposal = propose_comfort_followup(label, "intent-shadow", reference, None)
    return proposal[0]["action"] if proposal else None


def _gate_reason(text):
    if _REAR_GLASS.search(text):
        return "rear_defog_unsupported"
    if _SEAT_VENT.search(text):
        return "seat_vent_unsupported"
    if _REPORTED.search(text):
        return "reported_speech"
    return None if can_suggest_comfort(text, REFERENCE, {}) else "not_eligible_for_comfort"


def _operational_entry(text):
    turn = begin_dialogue({"messages": [HumanMessage(content=text)]}, user="evaluation",
                          now=0, timeout=300, reference=REFERENCE, preferences={})
    plan = route_turn(turn, mode="active", disabled_rules=set(), enable_services=True,
                      semantic_followup=True, semantic_mode="active")["intent"]
    return bool(plan.get("semantic"))


def _tfidf(text):
    started = perf_counter()
    result = diagnose(text, prototypes=PROTOTYPES)
    prediction = result["prediction"]
    scores = result["scores"]
    winner, second = sorted(scores.values(), reverse=True)[:2]
    return {"label": prediction.label, "scores": scores, "margin": winner - second,
            "latency_seconds": perf_counter() - started}


def _single_rows(examples, backend):
    rows = []
    for example in examples:
        reached = _operational_entry(example.text)
        observation = backend(example.text)
        label = observation["label"]
        action = shadow_action(label, REFERENCE)
        reason = _gate_reason(example.text) or (None if reached else "already_routed")
        rows.append({
            **example.model_dump(), "prediction": label, "margin": observation["margin"],
            "scores": observation["scores"], "latency_seconds": observation["latency_seconds"],
            "reached_semantic": reached, "route_eligible": not reason and action is not None and observation["margin"] > 0,
            "gate_reason": reason, "candidate_action": action, "gold_action": shadow_action(example.label, REFERENCE),
        })
    return rows


def _other_metrics(test):
    result = {}
    for subtype in sorted(OTHER_SUBTYPES):
        group = [row for row in test if row["label"] == "other" and row["subtype"] == subtype]
        if group:
            result[subtype] = {"samples": len(group), "forced_comfort_predictions": sum(
                row["prediction"] != "other" for row in group
            ), "incorrect_accepts": sum(row["calibration_gate_accepts"] for row in group)}
    return result


def _compound_report(compounds, backend, temperature, threshold):
    rows = []
    counts = Counter()
    for sample in compounds:
        raw, gated = set(), set()
        details = []
        reason = _gate_reason(sample.text)
        text = re.sub(r"又([^又，,。；;]{1,12})又", r"\1，而且", sample.text)
        clauses = [part.strip() for part in _COMPOUND_BOUNDARY.split(text) if part.strip()]
        for clause in clauses:
            result = backend(clause)
            label = result["label"]
            confidence = max(distribution(result["scores"], temperature, labels=LABELS).values())
            if label != "other":
                raw.add(label)
                action = shadow_action(label, REFERENCE)
                if (not reason and not _gate_reason(clause) and action and threshold is not None
                        and result["margin"] > 0 and confidence >= threshold):
                    gated.add(label)
            details.append({"text": clause, "label": label, "confidence": confidence, "margin": result["margin"]})
        gold = set(sample.labels)
        conflicts = [sorted(pair) for pair in _CONFLICTING_NEEDS if pair <= raw]
        if conflicts:
            reason = reason or "conflicting_candidate_needs"
            gated.clear()
        if gold:
            counts["comfort_cases"] += 1
            counts["raw_comfort_exact"] += raw == gold
            counts["gated_comfort_exact"] += gated == gold
        else:
            counts["non_comfort_cases"] += 1
            counts["non_comfort_with_gated_candidate"] += bool(gated)
        for mode, predicted in (("raw", raw), ("gated", gated)):
            counts[f"{mode}_exact"] += predicted == gold
            counts[f"{mode}_tp"] += len(predicted & gold)
            counts[f"{mode}_fp"] += len(predicted - gold)
            counts[f"{mode}_fn"] += len(gold - predicted)
        rows.append({**sample.model_dump(), "raw_candidates": sorted(raw), "gated_candidates": sorted(gated),
                     "gate_reason": reason, "conflicting_needs": conflicts, "clauses": details})
    metrics = {}
    for mode in ("raw", "gated"):
        exact, tp, fp, fn = (counts[f"{mode}_{key}"] for key in ("exact", "tp", "fp", "fn"))
        metrics[mode] = {"exact": exact, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)}
    return {"samples": len(rows), "comfort_samples": counts["comfort_cases"],
            "non_comfort_samples": counts["non_comfort_cases"],
            "raw_comfort_exact": counts["raw_comfort_exact"], "gated_comfort_exact": counts["gated_comfort_exact"],
            "non_comfort_with_gated_candidate": counts["non_comfort_with_gated_candidate"], **metrics}, rows


def evaluate(examples, compounds, sources, *, embedding, output: Path, risk_budget=.05, min_accepted=10):
    backends = {"tfidf": _tfidf}
    if embedding is not None:
        backends["embedding"] = embedding.score
    summaries, predictions, curves, compound_rows = {}, [], [], []
    for name, backend in backends.items():
        rows = _single_rows(examples, backend)
        fit = fit_temperature([row for row in rows if row["split"] == "prob_calibration"], labels=LABELS)
        temperature = fit["temperature"]
        for row in rows:
            row["confidence"] = max(distribution(row["scores"], temperature, labels=LABELS).values())
        threshold = _threshold([row for row in rows if row["split"] == "route_calibration"], risk_budget, min_accepted)
        value = threshold["threshold"]
        for row in rows:
            row["calibration_gate_accepts"] = accepts_threshold(row, value)
        test = [row for row in rows if row["split"] == "test_candidate"]
        inherited = [row for row in test if row["id"].startswith("p5_")]
        multi, observed = _compound_report(compounds, backend, temperature, value)
        summaries[name] = {
            "classification": class_metrics(test, labels=LABELS),
            "embedding_subset_accuracy": class_metrics(inherited, labels=LABELS)["accuracy"],
            "proposal_gate": _measure(test, lambda row: row["calibration_gate_accepts"]),
            "non_comfort_breakdown": _other_metrics(test), "compounds": multi,
            "scoring_latency_p95_seconds": percentile(sorted(row["latency_seconds"] for row in test), .95),
            "fit_temperature": fit, "route_threshold": threshold,
        }
        predictions.extend({"backend": name, **row} for row in rows)
        curves.extend({"backend": name, **row} for row in risk_curve(test))
        compound_rows.extend({"backend": name, **row} for row in observed)
    report = {
        "dataset_status": "visible_assistant_authored_challenge", "dataset_sha256": sources,
        "label_space": LABELS, "control": "offline_shadow_only",
        "embedding": {"model": embedding.model_id, "sha256": embedding.fingerprint} if embedding else None,
        "single_test_samples": sum(row.split == "test_candidate" for row in examples),
        "reference_state": REFERENCE, "risk_budget_calibration": risk_budget,
        "min_accepted_calibration": min_accepted, "backends": summaries,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", report)
    _csv(output / "predictions.csv", predictions)
    _csv(output / "risk_coverage.csv", curves)
    _csv(output / "compound_predictions.csv", compound_rows)
    return report
