"""Selective cascade with explicit stage outcomes and a shared context snapshot."""
from __future__ import annotations

import time

from langchain_core.messages import HumanMessage

from app.agent.decision import attempt, from_local_plan
from app.agent.dialogue import TurnContext
from app.agent.embedding_shadow import EmbeddingShadow
from app.agent.policy import comfort_proposal, plan_reply, policy_for, resolve_session
from app.agent.routing import contextual_control, rule_candidates, vague_selection
from app.agent.semantic import diagnose, fuse_scores
from app.agent.task_dag import RULE_ID, requested_dag
from app.memory.intent import explicit_preference_updates, preference_updates, requested_forget
from app.safety.authorization import (
    can_suggest_comfort, has_same_device_conflict, is_standalone_window_open_request, needs_relative_device,
)
from app.safety.confirmation import (
    detect_followup, is_affirmative_reply, is_explicit_confirmation, observed_keep_constraints, references_prior_action,
)
from app.services.amap_uri import map_provider
from app.services.authority import resume_service_choice
from app.services.intent import ROUTE_ORIGIN_PROMPT, choice_number, navigation_destination, route_from_followup
from app.services.route_choice import selected_destination


def route_turn(turn: TurnContext, *, mode: str, disabled_rules: set[str], enable_services: bool,
               semantic_followup: bool, semantic_mode: str, embedding_shadow: EmbeddingShadow | None = None,
               semantic_encoder: EmbeddingShadow | None = None,
               task_dag: bool = True) -> dict:
    """Decide a local candidate or abstain to the LLM. No tool or memory writes."""
    text = turn.text or ""
    reference, preferences = turn.reference, turn.preferences
    temperature = preferences.get("temperature_c")
    updates = turn.state_patch()
    attempts = []
    evidence = {}
    constraints = observed_keep_constraints(text)

    def finish(stage: str, plan: dict, reason: str, patch: dict | None = None) -> dict:
        updates.update(patch or {})
        if plan["decision"] == "reset":
            updates["dialogue_snapshot"].update(valid=False, history_start=updates["history_start"],
                                                device_focus=None, pending_action=None,
                                                pending_preference=None, pending_route=None)
        plan = {**evidence, **plan}
        candidate = from_local_plan(plan, constraints=constraints)
        policy = policy_for(candidate, plan, updates)
        attempts.append(attempt(stage, candidate.status, reason))
        decision = {**plan, "candidate": candidate.model_dump(mode="json"),
                    "attempts": attempts, "policy": policy.model_dump(mode="json")}
        return {**updates, "intent": decision}

    # Session control has priority over new requests. Predictors never consume confirmations.
    session = resolve_session(turn)
    if session:
        plan, patch = session
        return finish("session", plan, "scoped_session_transition", patch)
    attempts.append(attempt("session", "abstain", "no_session_transition"))

    dag = requested_dag(text, enable_services=enable_services)
    if dag is not None:
        if not dag:
            return finish("context", plan_reply("clarify", "请明确每个步骤及目标，并说明哪一步成功后才能继续。"),
                          "unresolved_task_dependencies")
        evidence["task_dag"] = dag
        if task_dag and mode == "active" and not (
            disabled_rules & {RULE_ID, *(node["rule_id"] for node in dag)}
        ):
            return finish("rule", {"layer": "rule", "decision": "dag", "rule_id": RULE_ID,
                                   "actions": [node["action"] for node in dag]}, "explicit_task_dependencies")
        attempts.extend([attempt("rule", "abstain", "dag_model_control"),
                         attempt("context", "abstain", "explicit_dependencies_require_order")])
        return finish("model", {"layer": "model", "decision": "model"}, "awaiting_llm")

    candidates = []
    if mode != "baseline":
        candidates = [match for match in rule_candidates(text, enable_services=enable_services)
                      if match["rule_id"] not in disabled_rules]
        if mode == "active" and len(candidates) == 1:
            return finish("rule", candidates[0], "unique_full_match")
        if candidates:
            evidence["shadow"] = {
                "rules": [candidate["rule_id"] for candidate in candidates],
                "actions": [candidate.get("actions") or candidate.get("action") for candidate in candidates],
                "conflict": len(candidates) > 1,
            }
    fields_to_forget = requested_forget(text)
    if fields_to_forget:
        return finish("rule", {"layer": "rule", "decision": "forget_preference",
                              "change_fields": sorted(fields_to_forget)}, "explicit_memory_delete")
    changes = explicit_preference_updates(text) if mode == "active" else preference_updates(text)
    if changes:
        return finish("rule", {"layer": "rule", "decision": "save_preference",
                              "save_changes": changes, "evidence": text}, "explicit_memory_write")
    rule_reason = ("baseline_disabled" if mode == "baseline" else "rule_conflict" if len(candidates) > 1
                   else "rule_shadow" if candidates else "no_unique_rule")
    attempts.append(attempt("rule", "abstain", rule_reason))

    route = turn.pending_route
    if enable_services and turn.fresh:
        if route and "places" in route:
            place = selected_destination(text, route["places"])
            if place:
                return finish("context", {"layer": "context", "decision": "selected_route",
                              "action": {"name": "plan_route", "args": {"origin": route["origin"], "destination": place["name"]}},
                              "selected_destination": place}, "verified_place_choice")
            if vague_selection(text) or choice_number(text) is not None:
                return finish("context", plan_reply("clarify", "请回复上面列表里的候选编号，例如“第一个”。"),
                              "ambiguous_place_choice", {"pending_route": route})
        resume = resume_service_choice(turn.messages)
        if resume:
            plan = {"layer": "context", "decision": "service_choice", "action": resume}
            if route and resume["name"] == "search_places":
                plan.update(decision="search_route", route_origin=route["origin"])
            if route and resume["name"] == "plan_route" and "destination" in route:
                plan.update(decision="selected_route", selected_destination=route["destination"])
            return finish("context", plan, "service_candidate_choice")

    if is_explicit_confirmation(text) or (mode == "active" and (
        is_affirmative_reply(text) or references_prior_action(text)
    )):
        return finish("context", plan_reply("clarify", "目前没有待确认的操作。你想调整什么？"), "missing_pending_action")
    if mode == "active" and enable_services and choice_number(text) is not None:
        return finish("context", plan_reply("clarify", "当前没有可用的对应候选，请重新说明要查询的地点。"),
                      "missing_service_candidate")

    if mode == "active" and enable_services and map_provider() != "amap_uri":
        if navigation_destination(text):
            return finish("context", plan_reply("clarify", ROUTE_ORIGIN_PROMPT), "missing_route_origin")
        if turn.fresh:
            previous = next((msg.content for msg in reversed(turn.messages[:-1])
                             if isinstance(msg, HumanMessage) and isinstance(msg.content, str)), "")
            followup_route = route_from_followup(text, navigation_destination(previous))
            if followup_route:
                return finish("context", {"layer": "context", "decision": "service", "action": followup_route},
                              "resolved_route_origin")

    if mode == "active":
        local = contextual_control(text, reference, preferences, focus=turn.focus)
        if local:
            return finish("context", local, "resolved_context_slots")
        if needs_relative_device(text, (turn.focus or {}).get("tool")):
            return finish("context", plan_reply("clarify", "你想调整哪个设备？请说明是空调温度还是风量。"),
                          "missing_verified_device")
        if has_same_device_conflict(text):
            return finish("context", plan_reply("clarify", "这条指令包含同一设备的操作和限制。请明确要执行的操作。"),
                          "conflicting_action_scope")

    # Detect the need, then ask Policy to construct the exact server-owned proposal.
    need = detect_followup(text, temperature, extended=mode == "active")
    if need:
        followup = comfort_proposal(need, user=turn.user, reference=reference, temperature=temperature)
        if followup:
            pending, question = followup
            extra = {} if need == "temperature_target" else {"comfort_need": need}
            return finish("context", plan_reply("clarify", question, **extra), "deterministic_followup",
                          {"pending_action": pending})

    context_reason = "no_reliable_context"
    if mode != "baseline" and semantic_mode != "off" and semantic_followup:
        if can_suggest_comfort(text, reference, preferences):
            started = time.perf_counter()
            lexical = diagnose(text)
            semantic = lexical["prediction"]
            evidence["semantic"] = {**semantic.as_dict(), "mode": semantic_mode,
                                    "latency_seconds": round(time.perf_counter() - started, 6)}
            if semantic_encoder is not None:
                try:
                    encoded = semantic_encoder.score(text)
                    scores = fuse_scores(lexical["scores"], encoded["scores"])
                    evidence["semantic"]["fusion"] = {
                        "scores": scores,
                        "candidates": sorted(scores, key=scores.__getitem__, reverse=True)[:2],
                        "latency_seconds": round(time.perf_counter() - started, 6),
                    }
                except Exception as exc:
                    evidence["semantic"]["fusion"] = {"error": type(exc).__name__}
            if embedding_shadow is not None:
                try:
                    observation = embedding_shadow.score(text)
                    proposal = comfort_proposal(observation["label"], user=turn.user,
                                                reference=reference, temperature=temperature)
                    observation["hypothetical_action"] = proposal[0]["action"] if proposal else None
                except Exception as exc:
                    observation = {"status": "error", "reason": type(exc).__name__}
                evidence["semantic"]["embedding_shadow"] = observation
            context_reason = ("semantic_below_gate" if not semantic.accepted else
                              "semantic_shadow" if semantic_mode == "shadow" or mode == "shadow"
                              else "semantic_no_safe_proposal")
            has_fusion = "candidates" in evidence["semantic"].get("fusion", {})
            if has_fusion:
                context_reason = ("fused_candidates_for_model" if mode == semantic_mode == "active"
                                  else "semantic_shadow")
            if mode == "active" and semantic_mode == "active" and semantic.accepted and not has_fusion:
                proposal = comfort_proposal(semantic.label, user=turn.user, reference=reference, temperature=temperature)
                if proposal:
                    pending, question = proposal
                    evidence["semantic"]["applied"] = True
                    return finish("context", plan_reply("semantic_proposal", question, comfort_need=semantic.label),
                                  "semantic_gate_accepted", {"pending_action": pending})
        else:
            context_reason = "not_eligible_for_semantic_proposal"
    if mode != "active" and is_standalone_window_open_request(text.strip()):
        previous = next((msg for msg in reversed(turn.messages[:-1]) if isinstance(msg, HumanMessage)), None)
        if previous and isinstance(previous.content, str) and is_standalone_window_open_request(previous.content):
            return finish("context", {"layer": "context", "decision": "actuate",
                                      "action": {"name": "set_windows", "args": {"is_open": True}}},
                          "baseline_repeated_request")
    attempts.append(attempt("context", "abstain", context_reason))
    return finish("model", {"layer": "model", "decision": "model"}, "awaiting_llm")
