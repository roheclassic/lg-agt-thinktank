from __future__ import annotations

from typing import Any

from src.state import ThinkTankState


ROUTING_ORDER = ["optimist", "skeptic", "domain_expert"]


def decide_next_speaker(state: ThinkTankState) -> dict[str, Any]:
    round_count = state["round_count"] + 1
    max_rounds = state["max_rounds"]
    last_blocked = state.get("last_blocked", False)
    blocked_agent = state.get("blocked_agent")
    deny_streak = state.get("deny_streak", 0)

    if state.get("circuit_breaker_open") or deny_streak >= 2:
        return {
            "round_count": round_count,
            "next_speaker": "synthesizer",
            "circuit_breaker_open": True,
        }

    if state.get("convergence_signal") or round_count >= max_rounds:
        return {"round_count": round_count, "next_speaker": "synthesizer"}

    if last_blocked and blocked_agent in ROUTING_ORDER:
        next_index = (ROUTING_ORDER.index(blocked_agent) + 1) % len(ROUTING_ORDER)
        return {"round_count": round_count, "next_speaker": ROUTING_ORDER[next_index]}

    if state["expected_difficulty"] == "hard" and round_count >= 4:
        return {"round_count": round_count, "next_speaker": "synthesizer"}

    if len(state["messages"]) >= 4:
        trust_floor = min(state["trust_scores"].values(), default=0.5)
        if trust_floor >= 0.8:
            return {"round_count": round_count, "next_speaker": "synthesizer"}

    next_speaker = ROUTING_ORDER[(round_count - 1) % len(ROUTING_ORDER)]
    return {"round_count": round_count, "next_speaker": next_speaker}

