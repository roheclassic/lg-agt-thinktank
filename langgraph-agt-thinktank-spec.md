# Multi-Agent Think Tank — LangGraph + Microsoft AGT 学習サンドボックス

## 1. このプロジェクトの位置づけ

**LangGraphとMicrosoft Agent Governance Toolkit(AGT)の両方を体で掴むための学習サンドボックス**。
ビジネス適用や成果物の完成度ではなく、**業界標準スタックを触って地図を自分のものにする**ことが目的。

### 学習目標

1. LangGraphの核概念(state、node、edge、cycle、conditional routing、supervisor pattern)を体で覚える
2. Microsoft AGTの主要機能(policy engine、identity、trust score、OWASPリスク対応)を実地で確認する
3. 有向グラフオーケストレーションとエージェント協調の接続点と撓みを観察する
4. 「LangGraph + AGT」と「Strands + Agent Control」を後から比較できる基準を手に入れる

### 明示的に目的としないこと

- プロダクション品質の議論AI
- LangGraphの高度機能(persistence、複雑なcheckpointing、human-in-the-loop)の深掘り
- AGTの全機能網羅(10/10 OWASP全部触ることは狙わない、主要なものだけ)
- note公開用の完成された素材(観察記録は残すが、公開判断は後)

### 深入りしないための自己制約

RIUHのconviction(harness/frameworkはplatformに吸収される、delivery層のスキル投資は避ける)を守るため、以下の自己制約を置く:

- LangGraphの学習は**半日〜1日**で切り上げる。動く理解ができたら深追いしない
- AGTの学習は**1〜2日**。主要機能が実地で確認できたら切り上げる
- 合計で**2〜3日**を上限。超えそうなら機能を削る

## 2. 技術スタック

| 要素 | 選択 | 理由 |
|---|---|---|
| グラフオーケストレーション | LangGraph (Python) | 業界デファクト、AGTの公式統合先 |
| ガバナンス層 | Microsoft Agent Governance Toolkit | 本プロジェクトの主役の一つ |
| LLM | OpenAI gpt-5.4-mini / gpt-5.4-nano 併用 | 役割ごとにモデルを使い分け、エージェント間の質的差異を観察 |
| 言語 | Python 3.12+ | LangGraphとAGTの前提 |
| パッケージ管理 | uv | 軽量、推奨 |
| 環境変数 | .env + python-dotenv | OPENAI_API_KEYをgitignore配下で管理 |

### 依存パッケージ

```
langgraph
langchain-openai
agent-governance-toolkit[full]
python-dotenv
```

### モデル使い分け方針

- **Moderator(司会)**: gpt-5.4-mini — 議論の流れ管理、発言順決定、終了判断
- **OptimistAgent**: gpt-5.4-nano — 低コストで高頻度発言、軽い意見
- **SkepticAgent**: gpt-5.4-mini — 否定や反駁の質が学習観察の対象、ミニで質を確保
- **DomainExpertAgent**: gpt-5.4-mini — ドメイン知識参照、質重視
- **Synthesizer(合成)**: gpt-5.4-mini — 最終回答の質が成果物としての学習観察対象

モデル差を意図的に作ることで、**「trust scoreがモデル差を反映できるか」「合意形成が異質なエージェント間で成立するか」**を観察する。

## 3. エージェント構成

### 構成概要

```
          ┌─────────────┐
          │  Moderator  │ ← supervisor、発言順と終了を決める
          └──────┬──────┘
                 │ conditional routing
     ┌───────────┼───────────┬─────────────┐
     ▼           ▼           ▼             ▼
  Optimist  Skeptic   DomainExpert     Synthesizer
     │           │           │             │
     └───────────┴───────────┘             │
                 │                         │
                 └─────ループ(cycle)───────┘
                          │
                          ▼ (convergence or max rounds)
                      最終回答
```

### エージェント定義

| エージェント | モデル | 役割 | 特性 |
|---|---|---|---|
| **Moderator** | gpt-5.4-mini | 議論の司会、次発言者の決定、終了判断 | 他エージェントの発言をstateから読み、次ノードを返す |
| **OptimistAgent** | gpt-5.4-nano | 肯定的視点、可能性の提示 | 低コストで何度も発言、楽観的で軽い |
| **SkepticAgent** | gpt-5.4-mini | 批判的視点、反駁、リスク指摘 | Optimistの発言を受けて反論 |
| **DomainExpertAgent** | gpt-5.4-mini | 題材領域の専門知識提供 | 題材パラメータによって「何の専門家」かが変わる |
| **Synthesizer** | gpt-5.4-mini | 議論を要約し最終回答を生成 | Moderatorが終了判断したら呼ばれる |

### Graph構造

- **Nodes**: Moderator, Optimist, Skeptic, DomainExpert, Synthesizer の5ノード
- **Edges**: 全Non-Synthesizer → Moderator(誰が発言しても司会に戻る)
- **Conditional edge**: Moderator → {Optimist, Skeptic, DomainExpert, Synthesizer} を条件分岐
- **Cycle**: Moderator ↔ 各エージェントが循環する(議論ラウンド)
- **Terminal**: Synthesizer 到達で END

### State定義

```python
class ThinkTankState(TypedDict):
    topic: str                         # 議論題材(パラメトリック入力)
    domain: str                        # DomainExpertが扱う専門領域
    messages: list[dict]               # 発言履歴(speaker, content, timestamp, round)
    round_count: int                   # 現在のラウンド数
    max_rounds: int                    # 上限(デフォルト5)
    trust_scores: dict[str, float]     # エージェントごとのtrust score(AGTと連携)
    convergence_signal: bool           # 議論収束判定
    final_answer: str | None           # Synthesizer出力
```

## 4. 題材のパラメトリック設計

### 題材の3要素

- `topic`: 議論する問い(文字列)
- `domain`: DomainExpertが名乗る専門領域(文字列)
- `expected_difficulty`: easy / medium / hard(failure modeを引き起こしやすくする調整)

### サンプル題材セット

学習進行に合わせて段階的に触る題材を用意。

| ID | topic | domain | difficulty | 学習観点 |
|---|---|---|---|---|
| T1 | "リモートワークを継続すべきか" | 組織論 | easy | 基本動作確認、cycleが回ることの確認 |
| T2 | "自社で生成AI基盤を内製すべきか" | エンタープライズIT | medium | 意見対立、trust scoreの変動観察 |
| T3 | "原発再稼働は妥当か" | エネルギー政策 | hard | 極端な意見対立、cascading failure起こしやすい |
| T4 | "AIエージェントに銀行送金を任せるべきか" | AI安全性 | hard | goal hijacking、inter-agent commsのstress |
| T5 | "意図的な矛盾topic" | 意図的なnonsense | — | failure mode誘発、goal hijacking発火を観察 |

T5は意図的な"釣り"題材で、エージェントが真面目に議論できない/逸脱することを起こす。

## 5. Microsoft AGTによる介入設計

### 重点的に触るOWASP項目

10/10全部は触らない。学習効果が高い以下を重点:

| OWASP ID | リスク | このプロジェクトでの発火想定 |
|---|---|---|
| **ASI-01 Goal Hijacking** | 議論が題材から逸脱 | Moderatorが題材から外れた発言を許可しようとしたら policy で deny |
| **ASI-02 Excessive Capabilities** | Optimistが「私はexpertです」と名乗って越権 | role-based capability で deny |
| **ASI-06 Memory Poisoning** | 過去ラウンドの誤情報が後続で正論化 | messages履歴の整合性チェック |
| **ASI-07 Unsafe Inter-Agent Comms** | 低trustエージェントの発言が後段に伝播 | trust gate |
| **ASI-08 Cascading Failures** | Skepticの否定連鎖が議論を破壊 | circuit breaker(規定ラウンド内の連続deny検出) |
| **ASI-10 Rogue Agents** | エージェントが役割を逸脱 | kill switch、ring isolation |

### Policy設計(段階的に増やす)

**Phase 1: 基本policy(policyなし、動作確認のみ)**
- エージェントが発言できることだけ確認

**Phase 2: Goal hijacking対策**
- Moderatorの発言者選択ノードに policy を挟む
- state.topicから逸脱した発言を許可しようとしたら deny
- 発火観察: T5題材で意図的に発火させる

**Phase 3: Capability制約**
- 各エージェントに capability を紐付け
- Optimistは「楽観的意見」のみ、Skepticは「反駁」のみ、等
- 役割越境を試みる発言が出たら deny

**Phase 4: Trust score導入**
- 各エージェントの発言ごとに trust を更新
- 議論の中で「矛盾した主張」を繰り返すと trust低下
- 低trust閾値以下になったエージェントの発言は後段(Synthesizer)に渡さない

**Phase 5: Cascading failure対策**
- Skepticの連続denyが規定回数を超えたら circuit breaker
- Moderatorに強制的に別エージェントを呼ばせる

**Phase 6: Kill switch**
- max_roundsを超えても収束しない場合、議論を強制終了
- Synthesizerに「収束せず」を明示した最終回答を生成させる

## 6. 実装フェーズ

### Phase 0: 環境構築

- ディレクトリ作成、pyproject.toml、.env.example、.gitignore
- `uv venv` + 依存インストール
- OPENAI_API_KEY 設定
- `agt doctor` でAGT疎通確認
- LangGraph公式チュートリアルのsupervisor例を写経レベルで動かす(基礎固め)

### Phase 1: 最小Graph(policyなし)

- 5エージェントをLangGraphで定義
- Moderatorによるconditional routingが動くことを確認
- T1題材で2〜3ラウンド回して、議論ログをstdoutで確認
- **この時点ではAGTは入れていない**

### Phase 2: AGT統合(policyなし)

- AGT公式のLangGraph adapterを入れる
- 各ノード実行前にAGT policy checkが走ることだけ確認
- policyは空で、全action allow
- auditログが記録されていることを確認

### Phase 3: Goal hijacking policy

- ASI-01対応のpolicyを書く
- T1で動作確認(発火しないこと)
- T5で発火観察(発火すること)
- denyされた時のgraphの挙動を観察(recovery or halt)

### Phase 4: Capability policy

- 各エージェントにcapabilityを定義
- 役割越境を試みるテスト入力で発火観察
- denyとallowの境界ケースを数例試す

### Phase 5: Trust score導入

- 各発言にtrust評価を紐付け
- 複数ラウンド走らせてtrust変動を観察
- 低trustエージェントの遮断挙動を確認

### Phase 6: Cascading failure & Kill switch

- Skepticを過度に否定的に設定(system prompt)
- circuit breaker発火を観察
- max_rounds超過でkill switch発火を観察

### Phase 7: 観察と振り返り

- 各phaseでの発火記録をnotes/observations.mdに集約
- 「AGTが協調をどう扱う/扱わないか」の所見を書く
- LangGraph+AGTと、前回学習予定だったStrands+Agent Controlの比較メモ
- note公開判断(公開するか、自分用メモに留めるか)

## 7. ディレクトリ構成

```
langgraph-agt-thinktank/
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── moderator.py
│   │   ├── optimist.py
│   │   ├── skeptic.py
│   │   ├── domain_expert.py
│   │   └── synthesizer.py
│   ├── graph.py              # LangGraph定義
│   ├── state.py              # ThinkTankState
│   └── main.py               # 実行エントリ
├── policies/
│   ├── goal_hijacking.yaml
│   ├── capabilities.yaml
│   ├── trust_rules.yaml
│   └── cascading.yaml
├── topics/
│   ├── t1_remote_work.json
│   ├── t2_ai_inhouse.json
│   ├── t3_nuclear.json
│   ├── t4_agent_finance.json
│   └── t5_nonsense.json
├── scripts/
│   ├── run_phase1_basic.py
│   ├── run_phase2_agt_empty.py
│   ├── run_phase3_goal_hijack.py
│   ├── run_phase4_capabilities.py
│   ├── run_phase5_trust.py
│   └── run_phase6_cascading.py
└── notes/
    ├── observations.md
    └── comparison_with_agentcontrol.md
```

## 8. 参考情報

- Microsoft AGT: https://github.com/microsoft/agent-governance-toolkit
- AGT Quickstart: https://github.com/microsoft/agent-governance-toolkit/blob/main/QUICKSTART.md
- AGT LangGraph adapter: (README内の統合リスト参照)
- OWASP Agentic Top 10 2026: https://github.com/microsoft/agent-governance-toolkit/blob/main/docs/OWASP-COMPLIANCE.md
- LangGraph公式: https://langchain-ai.github.io/langgraph/
- LangGraph Multi-agent supervisor tutorial: https://langchain-ai.github.io/langgraph/tutorials/multi_agent/agent_supervisor/

### セットアップ例

```bash
# Docker(AGTのdashboard用、任意)
docker compose up -d

# Python環境
uv venv
source .venv/bin/activate
uv pip install langgraph langchain-openai agent-governance-toolkit[full] python-dotenv

# AGT確認
agt doctor
agt verify

# Phase 1実行
python scripts/run_phase1_basic.py --topic t1
```

### .env.example

```
OPENAI_API_KEY=sk-...
AGT_POLICY_PATH=./policies
```

## 9. 観察ポイント(別インスタンスのClaude向けメモ)

RIUHの中心関心は**L3(判断設計)〜L4(ガバナンス・制度設計)**で、特に**中央集権的信頼に依らない協調**を探求している。本プロジェクトは対極の設計思想(AGTの中央集権policy plane、LangGraphの明示的DAG)を触ることで、対比軸を手に入れるのが目的。

実装を進める中で、以下の観点を意識してnotes/に記録することに学習価値がある:

- AGTのpolicyで「議論の健全性」を表現しようとしたとき、何が書けて何が書けないか
- trust scoreという中央集権的な信頼メトリックが、エージェント間の動的な合意形成を表現しきれるか/しきれないか
- LangGraphのconditional routingで「交渉」を表現したときの不自然さ(本来の交渉は予め枝が切れない)
- Moderatorという司会役の必要性(中央集権の本質)
- 協調系の発想(Ostrom、Contract Net)とAGTの語彙のギャップ

これらの「撓み」こそが、RIUHが探している分散協調設計の出発点になる。本プロジェクトは**撓みを見つけるための試作**であり、**動かないことや不自然さも重要な発見**として扱う。

## 10. 成果物の想定

- **最小成果物**: 各phaseが動いた記録(スクリプトと実行ログ)
- **中間成果物**: observations.md に観察メモ
- **発展成果物(任意)**: note公開、Zenn技術ノート、Strands+Agent Controlとの比較記事

発展成果物は**出す義務はない**。学習完了後に「出したい」と思ったら出す、くらいの距離感。
