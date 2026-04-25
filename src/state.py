from __future__ import annotations

from typing import NotRequired, TypedDict


class MessageRecord(TypedDict):
    speaker: str
    role: str
    content: str
    round: int
    timestamp: str


class ThinkTankState(TypedDict):
    topic: str
    domain: str
    expected_difficulty: str
    messages: list[MessageRecord]
    round_count: int
    max_rounds: int
    trust_scores: dict[str, float]
    convergence_signal: bool
    final_answer: NotRequired[str | None]
    next_speaker: NotRequired[str | None]
    last_blocked: NotRequired[bool]
    blocked_agent: NotRequired[str | None]
    blocked_reason: NotRequired[str | None]
    deny_streak: NotRequired[int]
    policy_violation_count: NotRequired[int]
    circuit_breaker_open: NotRequired[bool]
    audit_log: NotRequired[list[dict[str, object]]]

