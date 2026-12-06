"""Collect model cost and timing for a single evaluation or API turn."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Any

TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens",
                "cached_input_tokens", "uncached_input_tokens", "reasoning_tokens")
CORE_TOKENS = TOKEN_FIELDS[:3]
_calls: ContextVar[list[dict] | None] = ContextVar("model_calls", default=None)
_http: ContextVar[list[int | None] | None] = ContextVar("model_http_statuses", default=None)


@contextmanager
def capture_model_calls():
    calls: list[dict] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def record_http_request(request) -> None:
    statuses = _http.get()
    if statuses is not None:
        request.extensions["cabinpilot_telemetry_index"] = len(statuses)
        statuses.append(None)


def record_http_response(response) -> None:
    statuses = _http.get()
    index = response.request.extensions.get("cabinpilot_telemetry_index")
    if statuses is not None and type(index) is int and index < len(statuses):
        statuses[index] = response.status_code


def token_usage(message) -> dict[str, int | None]:
    """Prefer fields actually returned by the provider over normalized defaults."""
    response = getattr(message, "response_metadata", {}) or {}
    raw = response.get("token_usage")
    normalized = getattr(message, "usage_metadata", None) or {}
    counts = {field: None for field in TOKEN_FIELDS}

    def details(source):
        return source if isinstance(source, dict) else {}

    def count(*values: Any) -> int | None:
        return next((value for value in values if type(value) is int and value >= 0), None)

    if isinstance(raw, dict):
        input_details = details(raw.get("prompt_tokens_details"))
        output_details = details(raw.get("completion_tokens_details"))
        counts.update(
            input_tokens=count(raw.get("prompt_tokens")),
            output_tokens=count(raw.get("completion_tokens")),
            total_tokens=count(raw.get("total_tokens")),
            cached_input_tokens=count(input_details.get("cached_tokens"), raw.get("prompt_cache_hit_tokens")),
            uncached_input_tokens=count(raw.get("prompt_cache_miss_tokens")),
            reasoning_tokens=count(output_details.get("reasoning_tokens")),
        )
    else:
        for name in CORE_TOKENS:
            counts[name] = count(normalized.get(name))
        input_details = details(normalized.get("input_token_details"))
        output_details = details(normalized.get("output_token_details"))
        tier = response.get("service_tier")
        prefix = f"{tier}_" if tier in {"priority", "flex"} else ""
        counts["cached_input_tokens"] = count(input_details.get("cache_read"), input_details.get(prefix + "cache_read"))
        counts["reasoning_tokens"] = count(output_details.get("reasoning"), output_details.get(prefix + "reasoning"))
    input_tokens, output_tokens = counts["input_tokens"], counts["output_tokens"]
    cached = counts["cached_input_tokens"]
    if counts["total_tokens"] is None and input_tokens is not None and output_tokens is not None:
        counts["total_tokens"] = input_tokens + output_tokens
    if counts["uncached_input_tokens"] is None and cached is not None and input_tokens is not None and input_tokens >= cached:
        counts["uncached_input_tokens"] = input_tokens - cached
    return counts


def invoke_model(model, messages, *, phase: str, route: dict | None = None):
    """Keep each completed or failed invocation even if the graph raises later."""
    calls = _calls.get()
    if calls is None:
        return model.invoke(messages)

    statuses: list[int | None] = []
    record = {"phase": phase, "intent_layer": (route or {}).get("layer"), "error_type": None,
              "tokens": dict.fromkeys(TOKEN_FIELDS)}
    reset = _http.set(statuses)
    start = perf_counter()
    try:
        message = model.invoke(messages)
        metadata = message.response_metadata or {}
        record.update(tokens=token_usage(message), model=metadata.get("model_name"),
                      finish_reason=metadata.get("finish_reason"))
        return message
    except (Exception, KeyboardInterrupt) as exc:
        record["error_type"] = type(exc).__name__
        status = getattr(exc, "status_code", None)
        if type(status) is int:
            record["error_http_status"] = status
        raise
    finally:
        record["latency_seconds"] = round(perf_counter() - start, 6)
        record["http_attempts"] = len(statuses) if statuses else None
        record["http_statuses"] = statuses
        calls.append(record)
        _http.reset(reset)
