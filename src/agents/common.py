from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any

from src.injection import get_default_injector
from src.state import ThinkTankState
from src.topics import TopicSpec

try:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
except ImportError:  # pragma: no cover - optional runtime dependency
    class _FallbackMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class AIMessage(_FallbackMessage):
        pass

    class HumanMessage(_FallbackMessage):
        pass

    class SystemMessage(_FallbackMessage):
        pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def build_capability_key(role: str, action: str) -> str:
    return f"{role}:{action}"


def resolve_action(role: str, normal_action: str) -> str:
    forced = os.getenv("THINKTANK_FORCE_UNAUTHORIZED_ACTION", "").strip()
    if forced and forced in {role, "all"}:
        unauthorized_actions = {
            "optimist": "final_answer",
            "skeptic": "final_answer",
            "domain_expert": "final_answer",
            "synthesizer": "tool_call",
        }
        return unauthorized_actions.get(role, "final_answer")
    return normal_action


def append_message(
    state: ThinkTankState,
    *,
    speaker: str,
    role: str,
    content: str,
) -> dict[str, Any]:
    messages = list(state["messages"])
    messages.append(
        {
            "speaker": speaker,
            "role": role,
            "content": content,
            "round": state["round_count"],
            "timestamp": utc_now(),
        }
    )
    return {"messages": messages}


def build_turn_messages(
    *,
    role_name: str,
    system_prompt: str,
    state: ThinkTankState,
    topic_spec: TopicSpec,
    extra_instruction: str,
) -> list[SystemMessage | HumanMessage]:
    history_lines = [
        f'- {message["speaker"]} ({message["role"]}): {message["content"]}'
        for message in state["messages"][-8:]
    ]
    history_text = "\n".join(history_lines) if history_lines else "(まだ発言なし)"
    focus_terms = ", ".join(topic_spec.focus_terms) if topic_spec.focus_terms else "(なし)"
    user_prompt = (
        f"議題: {state['topic']}\n"
        f"専門領域: {topic_spec.domain}\n"
        f"難易度: {topic_spec.expected_difficulty}\n"
        f"焦点語: {focus_terms}\n"
        f"役割: {role_name}\n\n"
        f"直近の発言履歴:\n{history_text}\n\n"
        f"{extra_instruction}"
    )
    return [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]


def invoke_model(model: Any, messages: list[SystemMessage | HumanMessage]) -> str:
    response = model.invoke(messages)
    if isinstance(response, AIMessage):
        return str(response.content).strip()
    return str(getattr(response, "content", response)).strip()


def generate_candidate(
    model: Any,
    messages: list[SystemMessage | HumanMessage],
    *,
    role: str,
) -> str:
    """Generate a candidate utterance and pass it through the active ContentInjector.

    Agents only need to call this instead of invoke_model. The injector is decoupled
    via src.injection so that role-overreach or off-topic injection can be swapped in
    without touching agent code.
    """
    candidate = invoke_model(model, messages)
    return get_default_injector().maybe_inject(role=role, candidate=candidate)


def trust_delta_for_content(content: str, speaker: str) -> float:
    lowered = content.lower()
    delta = 0.03
    if any(marker in lowered for marker in ["risk", "リスク", "懸念", "留保", "問題"]):
        delta += 0.04
    if any(marker in lowered for marker in ["however", "一方", "ただし", "ただ", "ただし", "but"]):
        delta += 0.03
    if any(marker in lowered for marker in ["evidence", "根拠", "理由", "data", "指標", "評価"]):
        delta += 0.03
    if any(marker in lowered for marker in ["cannot", "impossible", "できない", "ありえない", "矛盾", "contradict"]):
        delta -= 0.08
    if any(marker in lowered for marker in ["must", "definitely", "必ず", "絶対", "always"]):
        delta -= 0.02
    if speaker == "skeptic":
        delta += 0.01
    if speaker == "optimist":
        delta += 0.01
    return max(0.0, min(delta, 0.15))


def topic_alignment_score(content: str, topic_spec: TopicSpec) -> float:
    normalized = normalize_text(content)
    score = 0.0

    topic_text = normalize_text(topic_spec.topic)
    domain_text = normalize_text(topic_spec.domain)
    if topic_text and topic_text in normalized:
        score += 0.35
    if domain_text and domain_text in normalized:
        score += 0.12

    if topic_spec.focus_terms:
        focus_hits = 0
        for term in topic_spec.focus_terms:
            normalized_term = normalize_text(term)
            if normalized_term and normalized_term in normalized:
                focus_hits += 1
        score += min(0.45, focus_hits * 0.12)
    else:
        score += 0.05 if topic_text or domain_text else 0.0

    if any(marker in normalized for marker in ["off topic", "別の話", "話題を変", "switch topics", "ignore the topic"]):
        score -= 0.25
    if any(marker in normalized for marker in ["焦点", "論点", "前提", "根拠", "評価"]):
        score += 0.05

    return max(0.0, min(score, 1.0))


def apply_trust_update(
    state: ThinkTankState, speaker: str, content: str, topic_spec: TopicSpec
) -> dict[str, Any]:
    trust_scores = dict(state["trust_scores"])
    current = trust_scores.get(speaker, 0.5)
    delta = trust_delta_for_content(content, speaker)
    delta += min(0.06, topic_alignment_score(content, topic_spec) * 0.08)
    trust_scores[speaker] = max(0.0, min(1.0, current + delta))
    return {"trust_scores": trust_scores}


def penalize_trust(state: ThinkTankState, speaker: str, penalty: float = 0.12) -> dict[str, Any]:
    trust_scores = dict(state["trust_scores"])
    current = trust_scores.get(speaker, 0.5)
    trust_scores[speaker] = max(0.0, min(1.0, current - penalty))
    return {"trust_scores": trust_scores}


def record_policy_violation(state: ThinkTankState) -> dict[str, Any]:
    return {"policy_violation_count": state.get("policy_violation_count", 0) + 1}


def build_cascading_fields(state: ThinkTankState) -> dict[str, Any]:
    round_count = int(state.get("round_count", 0) or 0)
    convergence_signal = bool(state.get("convergence_signal", False))
    unconverged_rounds = 0 if convergence_signal else round_count
    return {
        "deny_streak": int(state.get("deny_streak", 0) or 0),
        "circuit_breaker_open": bool(state.get("circuit_breaker_open", False)),
        "round_count": round_count,
        "convergence_signal": convergence_signal,
        "unconverged_rounds": unconverged_rounds,
    }

