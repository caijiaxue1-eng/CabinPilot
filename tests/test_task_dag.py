import json

from app.agent.task_dag import requested_dag
from scripts.evaluate_dag import DATA, Example, evaluate


def fixture(case_id):
    return Example.model_validate(next(
        row for row in json.loads(DATA.read_bytes()) if row["scenario"]["id"] == case_id
    ))


def test_join_waits_for_both_roots():
    result = evaluate(fixture("complex_parallel_join"), "funnel_dag", True, live=False)
    assert result["passed"]
    turn, = result["turns"]
    assert turn["model_requests"] == 0
    assert list(turn["task_dag"]["statuses"].values()) == ["succeeded"] * 3


def test_model_cannot_run_a_dependent_node_in_its_roots_batch():
    example = fixture("complex_parallel_join")
    first, second = example.offline_batches[0]
    example.offline_batches[0] = [[*first, *second]]
    result = evaluate(example, "funnel", False, live=False)
    assert not result["passed"]
    assert result["final_state"]["fan_speed"] == 2
    turn, = result["turns"]
    rejection = next(record for record in turn["tool_results"] if record["name"] == "set_fan_speed")
    assert rejection["data"]["error_code"] == "DAG_STEP_NOT_READY"


def test_failed_root_skips_dependent_node_but_preserves_independent_result():
    example = fixture("complex_partial_branch")
    result = evaluate(example, "funnel_dag", True, live=False)
    assert result["passed"]
    turn, = result["turns"]
    assert list(turn["task_dag"]["statuses"].values()) == ["failed", "succeeded", "skipped"]
    assert {call["name"] for call in turn["tool_calls"]} == {"get_weather", "get_cabin_environment"}


def test_invalid_dag_does_not_partially_execute():
    assert requested_dag("先打开车窗，成功后再关闭车窗。", enable_services=True) == []
    assert requested_dag("先查南京天气，成功后再播放音乐。", enable_services=True) == []
    assert requested_dag("翻译：先打开车窗，成功后再调风量。", enable_services=True) is None
