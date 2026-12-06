"""Usage summaries and spreadsheet-friendly turn review."""
from __future__ import annotations

from collections import Counter
from math import ceil

from app.llm.telemetry import CORE_TOKENS, TOKEN_FIELDS
from app.evaluation.scenario_schema import ACTUATOR_FIELD
from app.evaluation.scenario_scoring import subset_match
from app.services.contracts import SERVICE_INPUTS

TURN_COLUMNS = (
    "case_id", "repeat_index", "suite", "turn_index", "trial_status", "intent_layer", "intent_decision",
    "intent_rule", "input", "model_fallback_reason", "latency_seconds", "model_requests", "model_requests_with_usage", "http_attempts",
    *TOKEN_FIELDS, "tool_calls", "tool_errors", "harness_stop_reason", "error",
    "turn_compliant", "semantic_label", "semantic_score", "semantic_margin",
    "semantic_applied", "semantic_latency_seconds", "local_terminal_reply",
    "candidate_status", "candidate_intent", "explicitness", "policy_disposition", "policy_reason", "abstained_stages",
    "dispatch_policy_outcomes", "execution_guard_outcomes",
    "embedding_shadow_status", "embedding_shadow_label", "embedding_shadow_score", "embedding_shadow_latency_seconds",
)


def percentile(sorted_values, fraction):
    return sorted_values[ceil(len(sorted_values) * fraction) - 1] if sorted_values else None


def review_rows(row):
    case = row["case"]
    result = row["result"]
    for index, turn in enumerate(result.get("turns", []), 1):
        labels = {
            "case_id": case["id"], "repeat_index": row["repeat_index"], "suite": row["suite"],
            "turn_index": index, "trial_status": result["status"],
        }
        values = {name: turn.get(name) for name in TURN_COLUMNS if name not in labels}
        values["tool_calls"] = len(turn.get("tool_calls", []))
        values["tool_errors"] = sum(
            tool.get("status") == "error"
            or (isinstance(tool.get("data"), dict) and tool["data"].get("success") is False)
            for tool in turn.get("tool_results", [])
        )
        for stage in ("dispatch_policy", "execution_guard"):
            values[f"{stage}_outcomes"] = ";".join(
                ":".join(str(value) for value in (tool["name"], record["status"], record.get("reason")) if value)
                for tool in turn.get("tool_results", []) if (record := tool.get(stage))
            )
        semantic = turn.get("local_semantic") or {}
        values.update(semantic_label=semantic.get("label"), semantic_score=semantic.get("score"),
                      semantic_margin=semantic.get("margin"), semantic_applied=semantic.get("applied"),
                      semantic_latency_seconds=semantic.get("latency_seconds"))
        observation = semantic.get("embedding_shadow") or {}
        values.update({f"embedding_shadow_{field}": observation.get(field)
                       for field in ("status", "label", "score", "latency_seconds")})
        candidate = turn.get("intent_candidate") or {}
        policy = turn.get("policy_decision") or {}
        values.update(candidate_status=candidate.get("status"), candidate_intent=candidate.get("intent"),
                      explicitness=candidate.get("explicitness"), policy_disposition=policy.get("disposition"),
                      policy_reason=policy.get("reason"),
                      abstained_stages=";".join(f"{entry['stage']}:{entry['reason']}" for entry in turn.get("route_attempts", [])
                                               if entry.get("status") == "abstain"))
        calls = [{"call_index": ix, **labels, **call} for ix, call in enumerate(turn.get("model_calls", []), 1)]
        yield {**labels, **values}, calls


def annotate_turn_compliance(case, result: dict) -> None:
    """Count observed turn requirements plus tool-request compliance, not gold intent labels."""
    for index, (step, turn) in enumerate(zip(case.steps, result.get("turns", [])), 1):
        checks = [passed for name, passed in result.get("checks", {}).items() if name.startswith(f"turn{index}.")]
        authorized = True
        for call in turn.get("tool_calls", []):
            name = call.get("name")
            args = call.get("args")
            if name in ACTUATOR_FIELD:
                expected = [item.args for item in step.required_calls if item.name == name]
                authorized &= name in step.allowed_actuators and (
                    not expected or any(subset_match(args, target) for target in expected)
                )
            elif name in SERVICE_INPUTS:
                expected_services = getattr(step, "expected_services", ())
                authorized &= any(item.name == name and subset_match(args, item.args) for item in expected_services)
        turn["turn_compliant"] = bool(checks and all(checks) and authorized
                                      and not turn.get("error") and not turn.get("harness_stop_reason"))


def summarize_layer_compliance(turns):
    metrics = {}
    for layer in ("rule", "context", "model"):
        measured = [turn["turn_compliant"] for turn in turns if turn.get("intent_layer") == layer
                    and turn.get("turn_compliant") is not None]
        metrics[layer] = {"evaluated_turns": len(measured), "compliant_turns": sum(measured),
                          "turn_compliance_rate": sum(measured) / len(measured) if measured else None}
    return metrics


def summarize_model_usage(turns):
    calls = [call for turn in turns for call in turn.get("model_calls", [])]
    requested = sum(turn.get("model_requests", 0) for turn in turns)
    times = sorted(call["latency_seconds"] for call in calls if call.get("latency_seconds") is not None)
    usage = {}
    for field in TOKEN_FIELDS:
        reported = [call["tokens"][field] for call in calls if call["tokens"].get(field) is not None]
        usage[field] = {
            "observed": sum(reported) if reported or not requested else None,
            "complete_total": sum(reported) if len(reported) == requested else None,
            "reported_calls": len(reported),
        }
    http = [call["http_attempts"] for call in calls if call.get("http_attempts") is not None]
    errors = Counter(call["error_type"] for call in calls if call.get("error_type"))
    return {
        "model_requests": requested,
        "recorded_model_calls": len(calls),
        "successful_model_requests": len(calls) - sum(errors.values()),
        "failed_model_requests": sum(errors.values()),
        "model_error_types": dict(errors),
        "calls_with_complete_usage": sum(
            all(call["tokens"].get(field) is not None for field in CORE_TOKENS) for call in calls
        ),
        "calls_with_http_attempts": len(http),
        "http_attempts_observed": sum(http) if http or not requested else None,
        "additional_http_attempts_observed": sum(max(0, value - 1) for value in http) if http or not requested else None,
        "model_latency_seconds": {"samples": len(times), "p50": percentile(times, .5), "p95": percentile(times, .95)},
        "tokens": usage,
    }
