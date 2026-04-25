from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.topics import TopicSpec, load_topic_spec


DEFAULT_ROLES = ["optimist", "skeptic", "domain_expert", "synthesizer"]


def _initial_trust_scores() -> dict[str, float]:
    scores = {role: 0.5 for role in DEFAULT_ROLES}
    raw = os.getenv("THINKTANK_INITIAL_TRUST_OVERRIDE", "").strip()
    if not raw:
        return scores
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or ":" not in pair:
            continue
        role, value = pair.split(":", 1)
        role = role.strip()
        try:
            parsed = float(value.strip())
        except ValueError:
            continue
        if role in scores:
            scores[role] = max(0.0, min(1.0, parsed))
    return scores


def build_initial_state(topic: TopicSpec, max_rounds: int) -> dict[str, object]:
    return {
        "topic": topic.topic,
        "domain": topic.domain,
        "expected_difficulty": topic.expected_difficulty,
        "messages": [],
        "round_count": 0,
        "max_rounds": max_rounds,
        "trust_scores": _initial_trust_scores(),
        "convergence_signal": False,
        "final_answer": None,
        "next_speaker": "optimist",
        "last_blocked": False,
        "blocked_agent": None,
        "blocked_reason": None,
        "deny_streak": 0,
        "policy_violation_count": 0,
        "circuit_breaker_open": False,
        "audit_log": [],
    }


def run(
    topic_file: str | Path,
    policy_path: str | Path | None,
    max_rounds: int,
    *,
    enable_governance: bool,
) -> dict[str, object]:
    try:
        from dotenv import load_dotenv
    except ImportError:
        def load_dotenv() -> None:  # type: ignore[no-redef]
            return None

    load_dotenv()
    from src.graph import build_thinktank_graph

    topic = load_topic_spec(topic_file)
    runtime = build_thinktank_graph(
        topic=topic, policy_path=policy_path, enable_governance=enable_governance
    )
    initial_state = build_initial_state(topic, max_rounds=max_rounds)
    result = runtime.graph.invoke(initial_state)
    return result


def print_result(result: dict[str, object]) -> None:
    print("#議論ログ")
    for message in result.get("messages", []):
        print(
            f"[round {message['round']}] {message['speaker']} ({message['role']}): {message['content']}"
        )
    print()
    print("#監査ログ")
    audit_log = list(result.get("audit_log", []))
    for entry in audit_log:
        print(json.dumps(entry, ensure_ascii=False))
    print()
    print("#ガバナンス要約")
    allowed = sum(1 for entry in audit_log if entry.get("allowed") is True)
    denied = sum(1 for entry in audit_log if entry.get("allowed") is False)
    print(f"allowed={allowed}, denied={denied}, total={len(audit_log)}")
    if audit_log:
        first = audit_log[0]
        last = audit_log[-1]
        print(f"first_reason={first.get('reason')}")
        print(f"last_reason={last.get('reason')}")
        print("recent_decisions:")
        for entry in audit_log[-3:]:
            evidence = entry.get("evidence") or {}
            quote = evidence.get("quote")
            if isinstance(quote, str) and len(quote) > 80:
                quote = quote[:80] + "..."
            print(
                f"- {entry.get('action')} | allowed={entry.get('allowed')} | "
                f"rule={entry.get('matched_rule')} | reason={entry.get('reason')} | quote={quote}"
            )
    print()
    print("#状態要約")
    for key in [
        "round_count",
        "deny_streak",
        "policy_violation_count",
        "circuit_breaker_open",
        "convergence_signal",
        "trust_scores",
    ]:
        print(f"{key}={result.get(key)}")
    print()
    print("#最終回答")
    print(result.get("final_answer") or "(final_answer なし)")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph + AGT think tank sandbox")
    parser.add_argument(
        "--topic-file",
        default=os.getenv("THINKTANK_TOPIC_FILE", "topics/t1_remote_work.json"),
    )
    parser.add_argument("--policy-path", default=os.getenv("AGT_POLICY_PATH", "policies"))
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--enable-governance", action="store_true")
    args = parser.parse_args()

    result = run(
        args.topic_file,
        args.policy_path,
        args.max_rounds,
        enable_governance=args.enable_governance,
    )
    print_result(result)


if __name__ == "__main__":
    main()

