"""LangGraph workflow for memory extraction, planning and guarded tool execution."""

import atexit
import json
import logging
import math
import os
import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from app.agent.comfort import COMFORT_HINT, COMFORT_PROMPT, ComfortHint, parse_comfort_hint
from app.agent.harness import (
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_TOOL_ROUNDS,
    build_bounded_tool_node,
    route_after_tools,
)
from app.agent.prompts import SERVICES_PROMPT, build_system_prompt
from app.agent.routing import (
    IntentDecision, IntentMode, batch_reply, current_results, local_tool_reply, model_history, terminal_tool_failure,
)
from app.agent.dialogue import begin_dialogue, finish_dialogue
from app.agent.embedding_shadow import EmbeddingShadow, load_embedding_shadow
from app.agent.router import route_turn
from app.agent.task_dag import progress as dag_progress
from app.agent.decision import attempt, from_model_calls
from app.agent.policy import PolicyDecision, comfort_proposal, memory_proposal, model_policy
from app.llm.client import build_llm
from app.llm.telemetry import invoke_model
from app.memory.proposal import PREFERENCE_HINT, PREFERENCE_PROMPT, PreferenceHint, can_offer_preference, parse_preference_hint
from app.memory.service import (
    forget_preferences, get_climate_preference, get_hvac_preference, save_preference_updates,
)
from app.memory.store import get_memory_store
from app.safety.authorization import can_suggest_comfort
from app.safety.confirmation import (
    CabinAction,
    PendingAction,
    observed_keep_constraints,
)
from app.safety.guard_node import build_guarded_tool_node
from app.simulator.cabin import cabin_simulator
from app.tools.cabin import (
    get_cabin_environment,
    set_air_circulation,
    set_fan_speed,
    set_front_defrost,
)
from app.tools.vehicle import get_vehicle_state, set_climate, set_windows

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_GREETING = re.compile(
    r"(?:你好|您好|嗨|哈喽)(?:[，,！!\s]*(?:我是|我叫)"
    r"(?!.*(?:帮我|给我|请|车窗|空调|风量|除雾|循环))[\w· \-]{1,24})?[。！!\s]*"
)
_FEEDBACK = re.compile(
    r"(?:你(?:这个|个|真是个)?(?:蠢货|笨蛋)|你怎么这么笨|"
    r"太(?:死板|僵硬|机械)了|(?:你)?怎么(?:总|又|老是)让我(?:重说|重复))[。！!？?\s]*"
)


class CabinPilotContext(TypedDict):
    """Per-invocation identity for long-term memory."""

    user_id: str


class CabinPilotState(MessagesState, total=False):
    pending_action: PendingAction | None
    confirmed_action: CabinAction | None
    confirmation_origin: dict | None
    reference_state: dict[str, Any]
    pending_preference: tuple[dict, str] | None
    pending_route: dict | None
    turn_owner: str
    followup_deadline: float
    history_start: int
    allow_service_choice: bool
    intent: IntentDecision
    device_focus: dict | None
    task_state: dict
    dialogue_snapshot: dict
    dialogue_version: int


def _create_sqlite_checkpointer() -> SqliteSaver:
    """Persist graph state by thread ID in a dedicated SQLite database."""
    configured_path = Path(
        os.getenv("CABINPILOT_CHECKPOINT_DB", "data/cabinpilot_checkpoints.sqlite")
    )
    db_path = PROJECT_ROOT / configured_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path, check_same_thread=False)
    try:
        connection.execute("PRAGMA busy_timeout = 5000")
        checkpointer = SqliteSaver(connection)
        checkpointer.setup()
    except Exception:
        connection.close()
        raise

    atexit.register(connection.close)
    logger.info("SQLite checkpointer: %s", db_path)
    return checkpointer


def build_agent(
    *,
    llm=None,
    memory_store: BaseStore | None = None,
    checkpointer=None,
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    enable_services: bool = False,
    semantic_followup: bool | None = None,
    intent_mode: IntentMode | None = None,
    followup_timeout: float | None = None,
    local_semantic: str | None = None,
    embedding_shadow: EmbeddingShadow | None = None,
    task_dag: bool = True,
):
    """Compile the agent with persistent defaults or injected dependencies."""
    store = memory_store if memory_store is not None else get_memory_store()
    if store is None:
        raise RuntimeError("Long-term Memory Store initialization failed.")
    saver = checkpointer if checkpointer is not None else _create_sqlite_checkpointer()

    tools = [
        get_vehicle_state,
        set_climate,
        set_windows,
        get_cabin_environment,
        set_fan_speed,
        set_air_circulation,
        set_front_defrost,
    ]
    if enable_services:
        from app.tools.services import SERVICE_TOOLS

        tools.extend(SERVICE_TOOLS)
    mode = intent_mode if intent_mode is not None else os.getenv("CABINPILOT_INTENT_MODE", "active")
    if mode not in {"active", "shadow", "baseline"}:
        raise ValueError("CABINPILOT_INTENT_MODE must be active, shadow, or baseline")
    timeout = followup_timeout if followup_timeout is not None else float(
        os.getenv("CABINPILOT_FOLLOWUP_TIMEOUT_SECONDS", "300")
    )
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("CABINPILOT_FOLLOWUP_TIMEOUT_SECONDS must be positive and finite")
    disabled_rules = {part.strip() for part in os.getenv("CABINPILOT_DISABLED_RULES", "").split(",")}
    if semantic_followup is None:
        semantic_followup = os.getenv("CABINPILOT_SEMANTIC_FOLLOWUP", "1") == "1"
    semantic_mode = local_semantic if local_semantic is not None else os.getenv(
        "CABINPILOT_LOCAL_SEMANTIC", "active"
    )
    if semantic_mode not in {"active", "shadow", "off"}:
        raise ValueError("CABINPILOT_LOCAL_SEMANTIC must be active, shadow, or off")
    embedding_dir = os.getenv("CABINPILOT_EMBEDDING_SHADOW_DIR", "").strip()
    bge_dir = os.getenv("CABINPILOT_BGE_DIR", "").strip()
    semantic_encoder = None
    if mode != "baseline" and semantic_mode != "off" and semantic_followup:
        if embedding_shadow is None and embedding_dir:
            embedding_shadow = load_embedding_shadow(str(Path(embedding_dir).expanduser().resolve()))
        if bge_dir and embedding_shadow is None:
            model_path = Path(bge_dir).expanduser()
            try:
                semantic_encoder = load_embedding_shadow(str((PROJECT_ROOT / model_path).resolve()))
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.warning("BGE unavailable (%s), using TF-IDF. Check CABINPILOT_BGE_DIR and model setup.",
                               type(exc).__name__)

    @lru_cache(maxsize=1)
    def get_model():
        return llm if llm is not None else build_llm()

    @lru_cache(maxsize=4)
    def bound_model(comfort: bool, preference: bool):
        offered = [*tools]
        if comfort:
            offered.append(ComfortHint)
        if preference:
            offered.append(PreferenceHint)
        return get_model().bind_tools(offered)

    def prepare_turn(state: CabinPilotState, runtime: Runtime[CabinPilotContext]) -> dict:
        """Create the scoped context once, then run the independent router."""
        user = runtime.context["user_id"].strip()
        climate = get_climate_preference(runtime.store, user)
        hvac = get_hvac_preference(runtime.store, user)
        preferences = hvac.model_dump() if hvac else {}
        if climate:
            preferences["temperature_c"] = climate.temperature_c
        turn = begin_dialogue(state, user=user, now=time.time(), timeout=timeout,
                              reference=cabin_simulator.get_state(), preferences=preferences)
        return route_turn(turn, mode=mode, disabled_rules=disabled_rules, enable_services=enable_services,
                          semantic_followup=semantic_followup, semantic_mode=semantic_mode,
                          embedding_shadow=embedding_shadow, semantic_encoder=semantic_encoder, task_dag=task_dag)

    def offer_reply(content, meta, *, pending_action=None, pending_preference=None) -> dict:
        if pending_action and not pending_action.get("proposal_id"):
            pending_action = {**pending_action, "proposal_id": uuid4().hex}
        return {
            "messages": [AIMessage(content=content, response_metadata=meta)],
            "pending_action": pending_action, "pending_preference": pending_preference,
            "followup_deadline": time.time() + timeout,
        }

    def record_model_outcome(decision, meta, candidate, policy, phase):
        """Retain every LLM interpretation; do not turn it into a trusted state update."""
        candidate_data = candidate.model_dump(mode="json")
        policy_data = policy.model_dump(mode="json")
        history = [*decision.get("model_decisions", []),
                   {"phase": phase, "candidate": candidate_data, "policy": policy_data}]
        updated = {**decision, "model_decisions": history}
        if decision["layer"] == "model" and len(history) == 1:
            updated.update(candidate=candidate_data, policy=policy_data,
                           attempts=[*decision["attempts"][:-1],
                                     attempt("model", candidate.status, "llm_" + policy.disposition)])
        meta.update(intent_candidate=updated["candidate"], route_attempts=updated["attempts"],
                    policy_decision=updated["policy"], model_decisions=history)
        return {"intent": updated}

    def agent_node(state: CabinPilotState, runtime: Runtime[CabinPilotContext]) -> dict:
        """Deliver resolved decisions or hand the unresolved turn to the model."""
        user = runtime.context["user_id"].strip()
        latest = state["messages"][-1]
        decision = state["intent"]
        meta = {"intent_layer": decision["layer"], "intent_decision": decision["decision"],
                "intent_candidate": decision["candidate"], "route_attempts": decision["attempts"],
                "policy_decision": decision["policy"], "model_decisions": decision.get("model_decisions", [])}
        if "rule_id" in decision:
            meta["intent_rule"] = decision["rule_id"]
        if "shadow" in decision:
            meta["intent_shadow"] = decision["shadow"]
        if "semantic" in decision:
            meta["local_semantic"] = decision["semantic"]
        if "slot_sources" in decision:
            meta["slot_sources"] = decision["slot_sources"]

        dag = decision.get("task_dag")
        if dag:
            completed = dag_progress(dag, state["messages"])
            if decision["decision"] == "dag" or not completed.ready:
                meta["task_dag"] = {"nodes": dag, "statuses": completed.statuses}
                if completed.ready:
                    return {"messages": [AIMessage(content="", response_metadata=meta, tool_calls=[
                        {**node["action"], "id": uuid4().hex, "type": "tool_call"} for node in completed.ready
                    ])]}
                user_text = next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
                reply = batch_reply(state["messages"], user_text)
                skipped = [node["clause"] for node in dag if completed.statuses[node["id"]] == "skipped"]
                if skipped:
                    reply += "\n前置步骤未成功，以下步骤未执行：" + "、".join(skipped) + "。"
                return {"messages": [AIMessage(content=reply, response_metadata=meta)]}

        if isinstance(latest, HumanMessage):
            policy = decision["policy"]
            if policy["disposition"] == "guarded_tools":
                actions = policy["actions"]
                return {"messages": [AIMessage(content="", response_metadata=meta, tool_calls=[
                    {**action, "id": uuid4().hex, "type": "tool_call"} for action in actions
                ])]}
            if policy["disposition"] == "save_preference":
                reply = save_preference_updates(runtime.store, user, decision["save_changes"], decision["evidence"])
                return {"messages": [AIMessage(content=reply, response_metadata=meta)]}
            if policy["disposition"] == "forget_preference":
                forget_preferences(runtime.store, user, set(decision["change_fields"]))
                return {"messages": [AIMessage(content="已清除你指定的长期偏好。", response_metadata=meta)]}
            if policy["disposition"] in {"reply", "clarify", "request_confirmation"}:
                return offer_reply(decision.get("reply", "请明确说明你希望执行的操作。"), meta, pending_action=state.get("pending_action")) | {
                    "pending_route": state.get("pending_route"),
                }
            current_text = latest.content.strip() if isinstance(latest.content, str) else ""
            if _GREETING.fullmatch(current_text) or _FEEDBACK.fullmatch(current_text):
                response = invoke_model(get_model(), [
                    SystemMessage(content="你是 CabinPilot。用自然简短的中文回应当前的问候、自我介绍或不满。"),
                    latest,
                ], phase="conversation", route=decision)
                candidate = from_model_calls([], constraints=[])
                patch = record_model_outcome(decision, meta, candidate, model_policy(candidate), "conversation")
                return {**patch, "messages": [AIMessage(content=response.content, usage_metadata=response.usage_metadata,
                                                       response_metadata={**response.response_metadata, **meta, "model_request": True})]}
        elif isinstance(latest, ToolMessage):
            user_text = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)
                              and isinstance(m.content, str)), "")
            for action, result in current_results(state["messages"]):
                dispatch = result.response_metadata.get("dispatch_policy") or {}
                if dispatch.get("status") != "clarify":
                    continue
                kind = dispatch.get("pending_kind")
                pending_action = None
                if kind == "confirm_action":
                    pending_action = {"user_id": user, "kind": kind, "action": action}
                elif kind == "temperature_target":
                    pending_action = {"user_id": user, "kind": kind, "action": None}
                policy = PolicyDecision(
                    disposition="request_confirmation" if kind == "confirm_action" else "clarify",
                    reason=dispatch["reason"],
                ).model_dump(mode="json")
                return {
                    **offer_reply(batch_reply(state["messages"], user_text),
                                  {**meta, "policy_decision": policy, "local_terminal_reply": True},
                                  pending_action=pending_action),
                    "intent": {**decision, "policy": policy},
                }
            if decision["decision"] == "batch":
                return {"messages": [AIMessage(content=batch_reply(state["messages"], user_text), response_metadata=meta)]}
            if decision["decision"] in {"search_route", "selected_route"} and decision.get("action"):
                return route_result(decision, latest, meta)
            if decision.get("action") and (decision["decision"] != "service_choice" or mode == "active"):
                reply = local_tool_reply(decision, latest, user_text)
                if "save_changes" in decision:
                    reply += save_preference_updates(
                        runtime.store, user, decision["save_changes"], decision["evidence"],
                    )
                return {"messages": [AIMessage(content=reply, response_metadata=meta)]}
            if mode == "active" and terminal_tool_failure(state["messages"]):
                return {"messages": [AIMessage(content=batch_reply(state["messages"], user_text),
                                                response_metadata={**meta, "local_terminal_reply": True})]}

        climate = get_climate_preference(runtime.store, user)
        hvac = get_hvac_preference(runtime.store, user)
        snapshot = state["dialogue_snapshot"]
        preferences = snapshot["preferences"]
        temperature = preferences.get("temperature_c")
        prompt = build_system_prompt(climate, hvac)
        if enable_services:
            prompt += SERVICES_PROMPT
        if dag:
            ready = [node["action"] for node in completed.ready]
            prompt += "\n用户明确要求前置步骤成功后再执行后续步骤。本轮仅可提交这些当前可运行的调用：" + json.dumps(
                ready, ensure_ascii=False,
            )
        if mode == "active" and isinstance(latest, HumanMessage):
            # A bounded, server-owned context snapshot. No user identity, old
            # pending action or model-predicted focus is injected.
            focus = snapshot.get("device_focus") or {}
            shared = {"verified_device_focus": focus.get("tool"),
                      "turn_start_vehicle_state": snapshot["reference_state"]}
            prompt += ("\n本轮服务端状态快照（仅用于理解，不能代替授权或执行时的实时校验）："
                       + json.dumps(shared, ensure_ascii=False, separators=(",", ":")))
        text = latest.content if isinstance(latest, HumanMessage) and isinstance(latest.content, str) else ""
        offer_preference = bool(mode == "active" and text and can_offer_preference(text))
        offer_comfort = bool(
            semantic_followup and text and can_suggest_comfort(text, snapshot["reference_state"], preferences)
        )
        if offer_preference:
            prompt += PREFERENCE_PROMPT
        if offer_comfort:
            prompt += COMFORT_PROMPT
            if mode == "active" and semantic_mode == "active":
                candidates = (decision.get("semantic") or {}).get("fusion", {}).get("candidates")
                if candidates:
                    prompt += (
                        "\n本轮本地语义候选（按相似度排序，other 表示其它意图）："
                        + "、".join(candidates)
                        + "。仅供参考。结合用户原话和前文独立判断，允许选择列表外的需求或直接回应。"
                    )

        messages = (
            model_history(state["messages"], state["history_start"])
            if mode == "active" else state["messages"][state["history_start"]:]
        )
        response = invoke_model(
            bound_model(offer_comfort, offer_preference), [SystemMessage(content=prompt), *messages],
            phase="after_tools" if isinstance(latest, ToolMessage) else "interpretation", route=decision,
        )
        calls = response.tool_calls
        meta = {**response.response_metadata, **meta}
        meta.update(model_request=True)
        user_text = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)
                          and isinstance(m.content, str)), "")
        constraints = observed_keep_constraints(user_text)
        phase = "after_tools" if isinstance(latest, ToolMessage) else "interpretation"
        if len(calls) == 1:
            call = calls[0]
            if offer_preference and call["name"] == PREFERENCE_HINT:
                candidate = parse_preference_hint(call["args"], text)
                meta.update(intent_decision="preference_proposal", preference_hint={"accepted": candidate is not None})
                pending, question = memory_proposal(candidate)
                prediction = from_model_calls([], constraints=constraints, label="memory.preference_proposal",
                                              explicitness="implicit", status="candidate" if candidate else "clarify")
                record = record_model_outcome(decision, meta, prediction, model_policy(prediction, pending=bool(pending)), phase)
                patch = offer_reply(question, meta, pending_preference=pending)
                patch["messages"][0].usage_metadata = response.usage_metadata
                return {**record, **patch}
            if offer_comfort and call["name"] == COMFORT_HINT:
                hint = parse_comfort_hint(call["args"], text)
                followup = (
                    comfort_proposal(hint.need, user=user, reference=snapshot["reference_state"], temperature=temperature) if hint else None
                )
                meta.update(intent_decision="comfort_proposal", comfort_hint={"accepted": bool(followup)})
                if followup:
                    pending, question = followup
                    meta["comfort_hint"]["need"] = hint.need
                else:
                    pending, question = None, "你希望怎样调整座舱？"
                prediction = from_model_calls([], constraints=constraints, label="comfort." + hint.need if hint else "comfort.unknown",
                                              explicitness="implicit", status="candidate" if followup else "clarify")
                record = record_model_outcome(decision, meta, prediction, model_policy(prediction, pending=bool(pending)), phase)
                patch = offer_reply(question, meta, pending_action=pending)
                patch["messages"][0].usage_metadata = response.usage_metadata
                return {**record, **patch}
        if decision["layer"] == "model":
            meta["intent_decision"] = "tools" if calls else "reply"
        candidate = from_model_calls(calls, constraints=constraints,
                                     status="abstain" if not calls and response.invalid_tool_calls else "candidate")
        review = model_policy(candidate)
        record = record_model_outcome(decision, meta, candidate, review, phase)
        if review.disposition == "guarded_tools":
            if [action.model_dump() for action in review.actions] != [
                {"name": call["name"], "args": call["args"]} for call in calls
            ]:
                raise RuntimeError("Policy-approved candidate does not match requested actions")
        elif calls:
            # Refuse to dispatch any actions which Policy did not hand to Harness.
            return {**record, "messages": [AIMessage(content="请明确说明要执行的操作。",
                                                    response_metadata=meta, usage_metadata=response.usage_metadata)]}
        elif review.disposition == "clarify" and not response.content:
            response = response.model_copy(update={"content": "请明确说明你希望执行的操作。"})
        return {**record, "messages": [response.model_copy(update={"response_metadata": meta})],
                "followup_deadline": time.time() + timeout}

    def route_result(decision: IntentDecision, message: ToolMessage, meta: dict) -> dict:
        data = message.artifact if isinstance(message.artifact, dict) else {}
        pending = None
        content = data.get("message", "本轮出行工具没有返回可用结果。")
        result = data.get("data") or {}
        if decision["decision"] == "search_route" and data.get("status") == "ok":
            places = [place for place in result.get("places", []) if place.get("name")
                      and type(place.get("lat")) in (int, float) and type(place.get("lon")) in (int, float)]
            if places:
                pending = {"origin": decision["route_origin"], "places": places}
                items = "、".join(f"{index}. {place['name']}" for index, place in enumerate(places, start=1))
                content = f"找到了这些地点：{items}。请告诉我你选第几个。"
        elif data.get("status") == "clarify" and result.get("candidates"):
            items = "、".join(f"{index}. {place['name']}"
                              for index, place in enumerate(result["candidates"], start=1))
            content += f"候选：{items}。请告诉我你选第几个。"
            if decision["decision"] == "search_route":
                pending = {"origin": decision["route_origin"]}
            else:
                pending = {"destination": decision["selected_destination"]}
        return {"messages": [AIMessage(content=content, response_metadata=meta)],
                "pending_route": pending, "followup_deadline": time.time() + timeout}

    builder = StateGraph(CabinPilotState, context_schema=CabinPilotContext)
    builder.add_node("prepare_turn", prepare_turn)
    builder.add_node("agent", agent_node)
    builder.add_node("finish_turn", finish_dialogue)
    bounded_tools = build_bounded_tool_node(
        build_guarded_tool_node(tools),
        max_tool_rounds=max_tool_rounds,
        max_tool_calls=max_tool_calls,
    )
    builder.add_node("tools", bounded_tools, input_schema=CabinPilotState)
    builder.add_edge(START, "prepare_turn")
    builder.add_edge("prepare_turn", "agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "finish_turn"})
    builder.add_conditional_edges("tools", route_after_tools, {"agent": "agent", END: "finish_turn"})
    builder.add_edge("finish_turn", END)
    return builder.compile(checkpointer=saver, store=store)
