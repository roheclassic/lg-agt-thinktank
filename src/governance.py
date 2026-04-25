from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_os.policies import PolicyOperator


@dataclass(frozen=True)
class GovernanceDecision:
    allowed: bool
    reason: str
    action: str
    payload: dict[str, Any]
    matched_rule: str | None = None
    evidence: dict[str, Any] | None = None


class GovernanceGate:
    def __init__(self, policy_path: str | Path | None = None, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.audit_log: list[dict[str, Any]] = []
        self._policy_path = Path(policy_path) if policy_path else None
        self._evaluator = None
        if not self.enabled:
            return
        try:
            from agent_os.policies import PolicyEvaluator
        except ImportError as exc:  # pragma: no cover - runtime dependency check
            raise RuntimeError(
                "agent-governance-toolkit が必要です。`uv pip install -e .` の後に実行してください。"
            ) from exc

        self._evaluator = PolicyEvaluator()
        if self._policy_path and self._policy_path.exists():
            self._evaluator.load_policies(str(self._policy_path))

    def _find_matching_rule(self, context: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        if self._evaluator is None:
            return None, None

        all_rules: list[tuple[Any, Any]] = []
        for doc in self._evaluator.policies:
            for rule in doc.rules:
                all_rules.append((rule, doc))
        all_rules.sort(key=lambda pair: pair[0].priority, reverse=True)

        for rule, doc in all_rules:
            condition = rule.condition
            ctx_value = context.get(condition.field)
            if ctx_value is None:
                continue

            op = condition.operator
            target = condition.value
            matched = (
                (op == PolicyOperator.EQ and ctx_value == target)
                or (op == PolicyOperator.NE and ctx_value != target)
                or (op == PolicyOperator.GT and ctx_value > target)
                or (op == PolicyOperator.LT and ctx_value < target)
                or (op == PolicyOperator.GTE and ctx_value >= target)
                or (op == PolicyOperator.LTE and ctx_value <= target)
                or (op == PolicyOperator.IN and ctx_value in target)
                or (op == PolicyOperator.CONTAINS and target in ctx_value)
                or (op == PolicyOperator.MATCHES and __import__("re").search(str(target), str(ctx_value)))
            )
            if matched:
                evidence_value = ctx_value
                if isinstance(evidence_value, str) and len(evidence_value) > 180:
                    evidence_value = evidence_value[:180] + "..."
                return rule.name, {
                    "policy": doc.name,
                    "field": condition.field,
                    "operator": op.value,
                    "expected": target,
                    "quote": evidence_value,
                }

        return None, None

    def check(
        self,
        *,
        action: str,
        payload: dict[str, Any],
        agent_id: str,
    ) -> GovernanceDecision:
        decision_payload = {"action": action, "agent_id": agent_id, **payload}
        if not self.enabled:
            matched_rule = None
            evidence = None
            decision = GovernanceDecision(
                allowed=True,
                reason="governance_disabled",
                action=action,
                payload=decision_payload,
                matched_rule=matched_rule,
                evidence=evidence,
            )
            self.audit_log.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    **asdict(decision),
                }
            )
            return decision
        assert self._evaluator is not None
        result = self._evaluator.evaluate(decision_payload)
        allowed = bool(getattr(result, "allowed", False))
        reason = str(getattr(result, "reason", ""))
        matched_rule = getattr(result, "matched_rule", None)
        evidence = None
        if matched_rule is not None:
            matched_rule, evidence = self._find_matching_rule(decision_payload)
        decision = GovernanceDecision(
            allowed=allowed,
            reason=reason,
            action=action,
            payload=decision_payload,
            matched_rule=matched_rule,
            evidence=evidence,
        )
        self.audit_log.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **asdict(decision),
            }
        )
        return decision

