"""Parse explicit dependencies and advance them using verified tool results."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TypedDict

from app.agent.routing import current_results, rule_candidates
from app.evaluation.trace import decode_tool_content
from app.safety.confirmation import CabinAction

RULE_ID = "task.explicit_dag"
_START = re.compile(r"^(?:请帮我|请|帮我)?先")
_NEXT = re.compile(r"[,;]\s*(?:都|均)?成功后(?:再)?\s*")
_INDEPENDENT = re.compile(r"[,;]\s*(?:同时|并且)\s*")
_STEP_KINDS = {"actuate", "service", "vehicle", "cabin", "cabin_settings", "cabin_detail"}
_FORBIDDEN = re.compile(r"[?？“”「」『』\"'\r\n]|如果|假如|除非|不要|保持|不变|"
                        r"别(?:开|关|查|调|动)|只(?:能|许|把|调|要|查|执行)")


class TaskNode(TypedDict):
    id: str
    depends_on: list[str]
    clause: str
    rule_id: str
    action: CabinAction


def requested_dag(text: str, *, enable_services: bool) -> list[TaskNode] | None:
    """Return None for ordinary requests and an empty list for malformed DAG requests."""
    text = unicodedata.normalize("NFKC", text).strip().rstrip("。! ")
    groups = _NEXT.split(text)
    start = _START.match(text)
    if start is None or len(groups) == 1:
        return None
    if len(groups) > 4 or _FORBIDDEN.search(text):
        return []
    groups[0] = groups[0][start.end():]
    nodes: list[TaskNode] = []
    prior: list[str] = []
    for group in groups:
        layer = []
        for clause in _INDEPENDENT.split(group):
            clause = clause.strip()
            choices = rule_candidates(clause, enable_services=enable_services)
            if len(choices) != 1:
                return []
            chosen = choices[0]
            if chosen["decision"] not in _STEP_KINDS or not chosen.get("action") or chosen.get("save_changes"):
                return []
            node = {"id": f"step_{len(nodes) + 1}", "depends_on": prior, "clause": clause,
                    "rule_id": chosen["rule_id"], "action": chosen["action"]}
            nodes.append(node)
            layer.append(node["id"])
        prior = layer
    # Distinct tool names make verified result attribution unambiguous.
    if len(nodes) > 6 or len({n["action"]["name"] for n in nodes}) != len(nodes):
        return []
    return nodes


@dataclass(frozen=True)
class Progress:
    ready: list[TaskNode]
    statuses: dict[str, str]


def progress(nodes: list[TaskNode], messages) -> Progress:
    """Nodes are stored topologically. A failed or unresolved result skips its descendants."""
    actions = {node["action"]["name"]: node["action"] for node in nodes}
    results = {}
    for action, message in current_results(messages):
        name = action["name"]
        dispatch = message.response_metadata.get("dispatch_policy", {})
        if action == actions.get(name) and dispatch.get("reason") != "UNPLANNED_OR_BLOCKED_STEP":
            results.setdefault(name, message)
    statuses = {}
    ready = []
    for node in nodes:
        prerequisites = {statuses[parent] for parent in node["depends_on"]}
        result = results.get(node["action"]["name"])
        if prerequisites & {"failed", "skipped"}:
            status = "skipped"
        elif prerequisites - {"succeeded"}:
            status = "pending"
        elif result is not None:
            message = result
            data = message.artifact if isinstance(message.artifact, dict) else decode_tool_content(message.content)
            status = ("succeeded" if message.status != "error" and isinstance(data, dict)
                      and data.get("success", True) is True and data.get("status", "ok") == "ok"
                      and message.response_metadata.get("execution_guard", {}).get("status") == "invoked"
                      else "failed")
        else:
            status = "ready"
            ready.append(node)
        statuses[node["id"]] = status
    return Progress(ready, statuses)
