from __future__ import annotations

import os


def build_chat_model(model_name: str) -> ChatOpenAI:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError(
            "langchain-openai が必要です。`uv pip install -e .` の後に実行してください。"
        ) from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY が必要です。.env.example を参考に設定してください。"
        )
    return ChatOpenAI(model=model_name, temperature=0.4, api_key=api_key)

