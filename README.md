# LangGraph + AGT 学習サンドボックス

LangGraph のマルチエージェント議論ループに Microsoft Agent Governance Toolkit を段階的に重ねる学習用サンドボックスです。

## 使い方

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
python -m src.main --enable-governance --topic-file topics/t1_remote_work.json
```

