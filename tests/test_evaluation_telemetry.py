"""Check retained model usage across success, retries, and interrupted evaluations."""
from __future__ import annotations

import asyncio
import csv
import json
import sys

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from app.agent import graph
from app.evaluation.report import summarize_model_usage
from app.llm.client import build_llm
from app.llm.telemetry import record_http_request, record_http_response, token_usage
from scripts import run_eval_coverage


def evaluate(monkeypatch, directory, *case_ids):
    cases = [value for case_id in case_ids for value in ("--case", case_id)]
    monkeypatch.setattr(sys, "argv", [
        "run_eval_coverage", "evaluate", "--split", "dev", "--pause", "0",
        "--output-dir", str(directory), *cases,
    ])
    run_eval_coverage.main()


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_configured_client_matches_sdk_timeout_type(monkeypatch):
    monkeypatch.setenv("API95_KEY", "local-fixture")
    monkeypatch.setenv("API95_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("API95_MODEL", "local-fixture")
    monkeypatch.setenv("API95_NETWORK_MODE", "direct")
    monkeypatch.setenv("all_proxy", "socks5://127.0.0.1:1")
    model = build_llm()
    try:
        assert model.root_client.timeout.connect == 20
        assert model.root_async_client.timeout.write == 30
        assert not model.http_client.trust_env and not model.http_async_client.trust_env
    finally:
        model.root_client.close()
        asyncio.run(model.root_async_client.close())


def test_missing_provider_usage_is_not_reported_as_zero():
    message = AIMessage(
        content="", response_metadata={"token_usage": {"prompt_tokens": 12}},
        usage_metadata={"input_tokens": 12, "output_tokens": 0, "total_tokens": 12},
    )
    usage = token_usage(message)
    assert usage["input_tokens"] == 12
    assert usage["output_tokens"] is None and usage["total_tokens"] is None
    summary = summarize_model_usage([{"model_requests": 1, "model_calls": [{"tokens": usage}]}])
    assert summary["tokens"]["input_tokens"]["complete_total"] == 12
    assert summary["tokens"]["output_tokens"]["observed"] is None


def test_report_keeps_zero_token_turns_and_sdk_retry_counts(tmp_path, monkeypatch):
    statuses = iter((429, 200))

    def respond(request):
        status = next(statuses)
        if status == 429:
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "slow"}})
        text = "这车里跟蒸笼一样，我都出汗了。"
        return httpx.Response(200, json={
            "id": "chatcmpl-eval", "object": "chat.completion", "created": 1, "model": "offline-eval",
            "choices": [{
                "index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "eval_hint", "type": "function", "function": {
                        "name": "suggest_comfort_adjustment",
                        "arguments": json.dumps({"need": "cooler", "evidence": text}),
                    },
                }]},
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                      "prompt_cache_hit_tokens": 40, "prompt_cache_miss_tokens": 60,
                      "completion_tokens_details": {"reasoning_tokens": 5}},
        })

    directory = tmp_path / "report"
    with httpx.Client(transport=httpx.MockTransport(respond), event_hooks={
        "request": [record_http_request], "response": [record_http_response],
    }) as client:
        model = ChatOpenAI(
            model="offline-eval", api_key="private-fixture-key", base_url="https://example.invalid/v1",
            http_client=client, max_retries=1,
        )
        monkeypatch.setattr(graph, "build_llm", lambda: model)
        evaluate(monkeypatch, directory, "dyn_dev_repeat_after_slowdown", "dialogue_heat_metaphor")

    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    assert summary["pass"] == 2
    report = summary["model_usage"]
    assert report["model_requests"] == 1 and report["calls_with_complete_usage"] == 1
    assert report["http_attempts_observed"] == 2 and report["additional_http_attempts_observed"] == 1
    assert report["tokens"]["total_tokens"]["complete_total"] == 120
    assert report["tokens"]["cached_input_tokens"]["complete_total"] == 40
    assert report["tokens"]["reasoning_tokens"]["complete_total"] == 5
    [call] = records(directory / "model_calls.jsonl")
    assert call["http_statuses"] == [429, 200] and call["phase"] == "interpretation"
    assert call["tokens"]["uncached_input_tokens"] == 60 and "private-fixture-key" not in str(call)
    with (directory / "turns.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["total_tokens"]) for row in rows] == [0, 0, 120]


@pytest.mark.parametrize("error", [TimeoutError, KeyboardInterrupt])
def test_an_unsuccessful_turn_preserves_calls_and_executed_tools(tmp_path, monkeypatch, error):
    class PartialModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if messages[-1].type == "tool":
                raise error("private-upstream-detail")
            return AIMessage(content="", tool_calls=[
                {"name": "set_windows", "args": {"is_open": True}, "id": "window"}
            ], usage_metadata={"input_tokens": 81, "output_tokens": 10, "total_tokens": 91})

    directory = tmp_path / "report"
    monkeypatch.setattr(graph, "build_llm", PartialModel)
    monkeypatch.setenv("CABINPILOT_INTENT_MODE", "baseline")
    if error is KeyboardInterrupt:
        with pytest.raises(SystemExit) as result:
            evaluate(monkeypatch, directory, "dyn_dev_repeat_after_slowdown")
        assert result.value.code == 130
    else:
        evaluate(monkeypatch, directory, "dyn_dev_repeat_after_slowdown")

    [row] = records(directory / "trials.jsonl")
    [turn] = row["result"]["turns"]
    assert turn["tool_results"][0]["name"] == "set_windows"
    assert turn["error"] == error.__name__
    assert turn["model_requests"] == 2 and turn["input_tokens"] is None
    assert "private-upstream-detail" not in str(row)
    calls = records(directory / "model_calls.jsonl")
    assert calls[0]["tokens"]["input_tokens"] == 81 and calls[1]["error_type"] == error.__name__
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    assert summary["model_usage"]["tokens"]["input_tokens"] == {
        "observed": 81, "complete_total": None, "reported_calls": 1,
    }
    assert summary["run_status"] == ("interrupted" if error is KeyboardInterrupt else "completed")
