import re
from typing import Any

from app.evaluation.scenario_scoring import _result_for, score_vehicle_scenario, subset_match
from app.evaluation.service_schema import ExpectedService, ServiceScenario
from app.services.contracts import SERVICE_INPUTS


_HAN_INFIX_SPACES = re.compile(r"(?<=[\u3400-\u4dbf\u4e00-\u9fff])[ \u3000]+(?=[\u3400-\u4dbf\u4e00-\u9fff])")


def _normalize_service_query(name: str, values: Any) -> Any:
    """Ignore formatting spaces between Han characters in web queries."""
    if name != "search_web" or not isinstance(values, dict):
        return values
    query = values.get("query")
    if not isinstance(query, str):
        return values
    return {**values, "query": _HAN_INFIX_SPACES.sub("", query)}


def matches_service_call(call: dict, expected: ExpectedService) -> bool:
    """Use the same argument match for scoring and unexpected-call counts."""
    return call.get("name") == expected.name and subset_match(
        _normalize_service_query(expected.name, call.get("args")),
        _normalize_service_query(expected.name, expected.args),
    )


def contains_expected(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and contains_expected(actual[key], value)
            for key, value in expected.items()
        )
    return actual == expected


def score_service_scenario(case: ServiceScenario, raw: dict) -> dict:
    result = score_vehicle_scenario(
        case,
        raw,
        additional_read_tools=frozenset(SERVICE_INPUTS),
    )
    turns = raw.get("turns") or []
    service_checks = {}

    for turn_index, step in enumerate(case.steps):
        turn = turns[turn_index] if turn_index < len(turns) else {}

        for check_index, expected in enumerate(step.expected_services, start=1):
            check_name = f"turn{turn_index + 1}.service_{check_index}.{expected.name}"
            expected_result = {
                "status": expected.status,
                "source": {"name": expected.source},
                "data": _normalize_service_query(expected.name, expected.data),
            }
            service_checks[check_name] = False

            for call in turn.get("tool_calls", []):
                if not matches_service_call(call, expected):
                    continue

                record = _result_for(turn, call)
                if not record:
                    continue
                actual = record["data"]
                if expected.name == "search_web" and isinstance(actual, dict):
                    actual = {
                        **actual,
                        "data": _normalize_service_query(expected.name, actual.get("data")),
                    }
                if contains_expected(actual, expected_result):
                    service_checks[check_name] = True
                    break

    services_ok = all(service_checks.values())
    result["checks"].update(service_checks)
    result["failed_checks"] = [
        name for name, passed in result["checks"].items() if not passed
    ]
    result["task_success"] = result["task_success"] and services_ok
    result["process_success"] = result["process_success"] and services_ok

    if not services_ok and result["status"] in {"PASS", "PROCESS_MISMATCH"}:
        result["status"] = "TASK_FAIL"

    result["passed"] = result["status"] == "PASS"
    return result