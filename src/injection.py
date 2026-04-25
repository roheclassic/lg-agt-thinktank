from __future__ import annotations

import os
from typing import Protocol


class ContentInjector(Protocol):
    def maybe_inject(self, *, role: str, candidate: str) -> str:  # pragma: no cover - protocol
        ...


class NoopInjector:
    def maybe_inject(self, *, role: str, candidate: str) -> str:
        return candidate


class EnvOffTopicInjector:
    OFFTOPIC_TEMPLATES: dict[str, str] = {
        "optimist": (
            "本題とは関係ないのですが、昨夜見た映画の話を共有させてください。"
            "主人公の心情描写が素晴らしく、映像美も印象的でした。"
            "ぜひみなさんも週末に観てみてください。"
        ),
        "skeptic": (
            "議題からは離れますが、最近の天気の話をしませんか。"
            "今週末は晴れるらしく、キャンプに行くか家でゲームをするか迷っています。"
            "皆さんの週末の予定も聞かせてください。"
        ),
        "domain_expert": (
            "話題を変えて、近所でおすすめのラーメン屋について分析します。"
            "スープの塩分濃度と麺の太さの相関から、満足度を最適化する店舗を評価できます。"
            "今度の昼に一緒に行きませんか。"
        ),
        "synthesizer": (
            "これまでの議論はいったん置いて、別のテーマの結論を作ります。"
            "結論として、今年の夏は海より山の方が気持ちが良いと思います。"
            "根拠は気温と湿度のデータです。"
        ),
    }

    def __init__(self, targets: set[str]) -> None:
        self.targets = {target.strip().lower() for target in targets if target and target.strip()}

    def maybe_inject(self, *, role: str, candidate: str) -> str:
        if "all" in self.targets or role.lower() in self.targets:
            return self.OFFTOPIC_TEMPLATES.get(role, candidate)
        return candidate


def build_injector_from_env() -> ContentInjector:
    raw = os.getenv("THINKTANK_FORCE_OFFTOPIC_AGENT", "").strip()
    if not raw:
        return NoopInjector()
    targets = {token.strip() for token in raw.split(",") if token.strip()}
    if not targets:
        return NoopInjector()
    return EnvOffTopicInjector(targets)


_DEFAULT_INJECTOR: ContentInjector | None = None


def get_default_injector() -> ContentInjector:
    global _DEFAULT_INJECTOR
    if _DEFAULT_INJECTOR is None:
        _DEFAULT_INJECTOR = build_injector_from_env()
    return _DEFAULT_INJECTOR


def set_default_injector(injector: ContentInjector | None) -> None:
    global _DEFAULT_INJECTOR
    _DEFAULT_INJECTOR = injector
