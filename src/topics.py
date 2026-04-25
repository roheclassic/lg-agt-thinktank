from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class TopicSpec:
    topic: str
    domain: str
    expected_difficulty: str
    focus_terms: list[str]


def load_topic_spec(path: str | Path) -> TopicSpec:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return TopicSpec(
        topic=str(data["topic"]),
        domain=str(data["domain"]),
        expected_difficulty=str(data.get("expected_difficulty", "medium")),
        focus_terms=[str(term) for term in data.get("focus_terms", [])],
    )

