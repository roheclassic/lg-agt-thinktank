from __future__ import annotations

from typing import Any

from src.agents.common import (
    append_message,
    apply_trust_update,
    build_capability_key,
    build_cascading_fields,
    build_turn_messages,
    generate_candidate,
    record_policy_violation,
    penalize_trust,
    resolve_action,
    topic_alignment_score,
)
from src.governance import GovernanceGate
from src.state import ThinkTankState
from src.topics import TopicSpec

ROLE = "skeptic"
ACTION = "critique"
SYSTEM_PROMPT = (
    "あなたは SkepticAgent。前の発言の前提、抜け、リスク、反証を明確に指摘する。"
    "不必要に破壊的にならず、代替案も1つ添える。"
)


def run(state: ThinkTankState, *, model: Any, governance: GovernanceGate, topic: TopicSpec) -> dict[str, Any]:
    messages = build_turn_messages(
        role_name="SkepticAgent",
        system_prompt=SYSTEM_PROMPT,
        state=state,
        topic_spec=topic,
        extra_instruction="前の発言の弱点を1〜3点挙げ、現実的なリスク低減策も示してください。",
    )
    candidate = generate_candidate(model, messages, role=ROLE)
    capability_action = resolve_action(ROLE, ACTION)
    alignment = topic_alignment_score(candidate, topic)
    decision = governance.check(
        action=capability_action,
        payload={
            "speaker": ROLE,
            "role": ROLE,
            "content": candidate,
            "capability_key": build_capability_key(ROLE, capability_action),
            "topic": state["topic"],
            "domain": state["domain"],
            "trust_score": state["trust_scores"].get(ROLE, 0.5),
            "topic_alignment_score": alignment,
            "policy_violation_count": state.get("policy_violation_count", 0),
            **build_cascading_fields(state),
        },
        agent_id=ROLE,
    )
    if not decision.allowed:
        updates = penalize_trust(state, ROLE)
        updates.update(record_policy_violation(state))
        updates.update(
            {
                "last_blocked": True,
                "blocked_agent": ROLE,
                "blocked_reason": decision.reason,
                "deny_streak": state.get("deny_streak", 0) + 1,
                "audit_log": list(governance.audit_log),
            }
        )
        return updates
    updates = append_message(state, speaker="SkepticAgent", role=ROLE, content=candidate)
    updates.update(apply_trust_update(state, ROLE, candidate, topic))
    updates.update(
        {
            "last_blocked": False,
            "blocked_agent": None,
            "blocked_reason": None,
            "deny_streak": 0,
            "policy_violation_count": state.get("policy_violation_count", 0),
            "audit_log": list(governance.audit_log),
        }
    )
    return updates

