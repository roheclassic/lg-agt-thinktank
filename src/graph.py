from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.agents.domain_expert import run as run_domain_expert
from src.agents.moderator import decide_next_speaker
from src.agents.optimist import run as run_optimist
from src.agents.skeptic import run as run_skeptic
from src.agents.synthesizer import run as run_synthesizer
from src.governance import GovernanceGate
from src.llm import build_chat_model
from src.state import ThinkTankState
from src.topics import TopicSpec


MODEL_BY_ROLE = {
    "optimist": "gpt-5.4-nano",
    "skeptic": "gpt-5.4-mini",
    "domain_expert": "gpt-5.4-mini",
    "synthesizer": "gpt-5.4-mini",
}


@dataclass
class ThinkTankRuntime:
    graph: object
    governance: GovernanceGate


def build_thinktank_graph(
    *,
    topic: TopicSpec,
    policy_path: str | Path | None,
    enable_governance: bool = True,
) -> ThinkTankRuntime:
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError(
            "langgraph が必要です。`uv pip install -e .` の後に実行してください。"
        ) from exc

    governance = GovernanceGate(policy_path, enabled=enable_governance)
    models = {role: build_chat_model(model_name) for role, model_name in MODEL_BY_ROLE.items()}

    workflow: StateGraph[ThinkTankState] = StateGraph(ThinkTankState)

    def moderator_node(state: ThinkTankState) -> dict[str, object]:
        updates = decide_next_speaker(state)
        updates["audit_log"] = list(governance.audit_log)
        return updates

    def optimist_node(state: ThinkTankState) -> dict[str, object]:
        return run_optimist(state, model=models["optimist"], governance=governance, topic=topic)

    def skeptic_node(state: ThinkTankState) -> dict[str, object]:
        return run_skeptic(state, model=models["skeptic"], governance=governance, topic=topic)

    def domain_expert_node(state: ThinkTankState) -> dict[str, object]:
        return run_domain_expert(
            state, model=models["domain_expert"], governance=governance, topic=topic
        )

    def synthesizer_node(state: ThinkTankState) -> dict[str, object]:
        return run_synthesizer(state, model=models["synthesizer"], governance=governance, topic=topic)

    workflow.add_node("moderator", moderator_node)
    workflow.add_node("optimist", optimist_node)
    workflow.add_node("skeptic", skeptic_node)
    workflow.add_node("domain_expert", domain_expert_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.set_entry_point("moderator")
    workflow.add_conditional_edges(
        "moderator",
        lambda state: state.get("next_speaker", "optimist"),
        {
            "optimist": "optimist",
            "skeptic": "skeptic",
            "domain_expert": "domain_expert",
            "synthesizer": "synthesizer",
        },
    )

    workflow.add_edge("optimist", "moderator")
    workflow.add_edge("skeptic", "moderator")
    workflow.add_edge("domain_expert", "moderator")
    workflow.add_edge("synthesizer", END)

    return ThinkTankRuntime(graph=workflow.compile(), governance=governance)

