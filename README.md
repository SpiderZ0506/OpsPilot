<p align="center">
  <img src="docs/images/logo.png" width="96" alt="OpsPilot logo"/>
</p>

<h1 align="center">OpsPilot · 企业 AIOps 智能运维 Agent</h1>

<p align="center">
  基于 LangGraph 意图路由 + 混合检索 RAG + 多工具协同的智能运维分析助手
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white"/>
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-1.x-1C3C3C"/>
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1.x-FF6F61"/>
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white"/>
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green"/>
</p>

OpsPilot 面向企业运维场景：先理解用户问题并抽取服务、时间范围等关键槽位，再路由到**知识问答 / 异常分析 / 运行报告 / 拓扑影响分析**四类子图；子图按需调用告警、指标、日志、变更和拓扑工具收集证据，最终输出结构化、可执行的运维结论。

项目覆盖从交互界面、Agent 编排、RAG 检索、遥测数据接入、可观测性到离线评测的完整链路，并提供可重复的基线指标来驱动 Prompt、模型和检索策略的迭代。

## ✨ 项目亮点

- **意图路由 + 子图工具裁剪**：`route_intent` 用结构化输出判断意图、抽取槽位；缺槽位/未知服务/低置信度时先追问，不盲目调用工具。每个子图只注册相关工具，减少“到处试探”。
- **混合检索 RAG**：结构感知切分 → 查询改写 → 向量召回 + BM25 召回 → RRF 融合 → BGE CrossEncoder 精排 → 带引用的回答，失败自动回退。
- **可切换的遥测数据源**：同一套工具协议支持 `fixture`（内置演示数据）、`replay`（录制故障窗口离线回放）和 `live`（Prometheus / Alertmanager / Loki 实时查询）。
- **真实故障录制与回放**：用 OpenTelemetry Demo + Prometheus + Loki 注入故障并录制窗口，支持事故级评测（根因、故障类型、证据覆盖）。
- **多轮会话与上下文治理**：SQLite 持久化会话和 LangGraph checkpoint；长会话做滚动摘要 + 确定性事实卡 + 单轮 prompt 裁剪。
- **稳定性护栏**：工具超时/重试、`[TOOL_TIMEOUT]`/`[TOOL_ERROR]` 降级约定、单轮工具预算、重复调用抑制和 `recursion_limit`。
- **双入口**：Streamlit 交互界面（流式输出、工具轨迹、会话管理）与 FastAPI + SSE 服务，复用同一套 Agent 与会话存储。
- **可观测性与评测**：LangSmith 全链路 trace，本地日志 `trace_id` 与 root run 对齐；Agent / RAG / 多轮 / 失败模式 / 事故级五类离线评测。

## 🖼️ 效果预览

<p align="center">
  <img src="docs/images/example.png" width="85%" alt="OpsPilot 界面示例"/>
</p>

## 🏗️ 系统架构

```mermaid
flowchart LR
    U[用户] --> UI[Streamlit UI]
    U --> API[FastAPI + SSE]
    UI --> RA[ReactAgent]
    API --> RA
    RA --> MEM[(SQLite<br/>会话 + checkpoint)]
    RA --> R{route_intent<br/>意图 + 槽位}
    R -->|知识问答| K[knowledge_qa]
    R -->|异常分析| I[incident_analysis]
    R -->|运行报告| P[report_generation]
    R -->|拓扑影响| T[topology_impact]
    R -->|缺槽位| C[clarify 追问]
    R -->|越界| O[out_of_scope]

    K --> RAG[RAG<br/>向量 + BM25 + RRF + rerank]
    I --> DS[数据源<br/>fixture / replay / live]
    P --> DS
    T --> DS
    DS --> MON[Prometheus / Alertmanager / Loki]
```

一次请求的主链路：

1. `ReactAgent.execute_stream_events()` 启动 LangGraph 父图；
2. `route_intent` 输出意图、置信度和槽位，必要时进入 `clarify` 追问；
3. 父图路由到对应业务子图，子图内部执行 ReAct 工具循环；
4. 流式事件统一为 `token` / `tool_start` / `tool_end` / `route` / `final`，同时推送给 Streamlit 和 SSE 客户端；
5. 回答与会话落库，LangSmith trace 与本地日志共享同一个 `trace_id`。

## 🔍 核心实现

### 1. 意图路由与槽位策略

- 五个意图：`knowledge_qa`、`incident_analysis`、`report_generation`、`topology_impact`、`out_of_scope`。
- LLM 结构化输出意图和槽位（服务名、时间范围、环境、严重度等），代码做归一化（如 `订单服务 → order-service`）和必填槽位校验。
- 未知服务或低置信度时进入确定性 `clarify` 节点，只返回追问，不调用模型/工具；下一轮沿用同一 `thread_id`。
- 每轮覆盖全部槽位字段，避免旧会话槽位污染新问题。

### 2. RAG 检索链路

```text
文档解析 → 标题结构感知切分（chunk 600 / overlap 80）
        → 查询改写（仅多概念问题，失败回退原问题）
        → 向量召回 20 条 + BM25 召回 20 条
        → RRF 融合 → BGE reranker 精排 top 5
        → 带【参考资料N】的上下文 → 回答附引用列表
```

- 嵌入模型：`BAAI/bge-small-zh-v1.5`；重排模型：`BAAI/bge-reranker-base`。
- BM25 使用 jieba 分词，英文/数字/错误码整词保留；`hybrid_enabled` 可回退纯向量检索。
- 查询改写只在问题包含多概念信号（“和”“与”“区别”等）时触发，降低单意图问题的额外开销。
- 回答要求基于参考资料并标注 `[1][2]` 引用；资料不足时明确说明“无法从知识库确认”。

### 3. 遥测数据源抽象

工具层统一依赖 `AIOpsDataSource` 协议，通过 `config/agent.yml` 或环境变量切换：

| 模式 | 用途 |
|---|---|
| `fixture` | 内置演示数据，单元测试和无依赖演示 |
| `replay` | 回放 `scripts/record_incident.py` 录制的故障窗口，离线可复现 |
| `live` | Prometheus / Alertmanager / Loki 实时查询，PromQL/LogQL 模板可配置 |

`auto` 模式在存在录制数据时优先 replay，否则回退 fixture；`live` 连接失败不会回退假数据，避免把演示数据当成生产数据。

### 4. 多轮上下文治理

- **每轮开始前**：超过 `context.trigger_tokens` 时，用 `AIOpsSummarizationMiddleware` 把旧消息压缩为摘要，并追加由代码生成的“事实卡”（槽位、最近工具调用、关键结果），最后 `update_state`。
- **单轮工具循环内**：`build_trim_middleware()` 只裁剪本次发给模型的 prompt，不调用模型、不修改 state。
- 摘要失败时降级为“删除旧消息 + 事实卡 + 最近 N 条”，保证主链路可用。
- 20 轮 A/B 测试中，主链路输入 tokens 下降约 **41%**，事实召回率和通过率保持 100%。

### 5. 稳定性与失败模式

- 模型调用显式设置超时和重试，避免 provider stall 导致长时间无响应。
- 工具统一用 `@tool_with_resilience` 注册：同步超时 + 重试，超时返回 `[TOOL_TIMEOUT]`，异常返回 `[TOOL_ERROR]`，提示词要求明确说明数据不可用。
- **Loop Guard**：单轮工具调用达到预算后移除 tools 并注入收敛提示；同名同参的重复调用只执行一次，防止工具风暴。
- 失败模式评测覆盖工具超时/异常、空数据、冲突证据、Prompt Injection、未知服务、报告无数据等场景。

### 6. 可观测性

- `utils/observability.py` 在入口处初始化 LangSmith；未配置 Key 时自动关闭，不影响启动。
- 每轮生成唯一 UUID，同时作为 LangSmith root run id 和本地日志 `trace_id`；会话 id 写入 `metadata.thread_id`，便于在 Threads 视图归组。
- metadata 包含入口、环境、服务、意图等字段，可按服务/意图/错误状态筛选。

## 🧰 技术栈

| 层次 | 技术 |
|---|---|
| Agent 框架 | LangChain 1.x、LangGraph（Router + 子图 + checkpoint） |
| 模型 | DeepSeek `deepseek-flash` |
| RAG | Chroma、HuggingFace Embeddings、rank_bm25、jieba、BAAI reranker |
| 数据接入 | Prometheus、Alertmanager、Loki、JSONL 录制回放 |
| 服务端 | FastAPI、SSE、SQLite（会话 + LangGraph SqliteSaver） |
| 前端 | Streamlit |
| 可观测性 | LangSmith、结构化日志（trace/conv/user） |
| 评测 | 自研 runner + 指标（工具、检索、引用、槽位、失败模式、事故） |

## 🚀 快速开始

### 1. 安装

```bash
git clone https://github.com/<your-github-username>/OpsPilot.git
cd OpsPilot

conda create -n aiops python=3.12 -y
conda activate aiops
pip install -r requirements.txt
```

> 国内网络可设置 `HF_ENDPOINT=https://hf-mirror.com` 加速 HuggingFace 模型下载。

### 2. 配置模型

```bash
cp config/model.example.yml config/model.yml
```

编辑 `config/model.yml` 填写 DeepSeek `api_key`；也可以留空，改用环境变量：

```bash
export DEEPSEEK_API_KEY="sk-..."          # PowerShell: $env:DEEPSEEK_API_KEY="sk-..."
```

`config/model.yml` 已被 `.gitignore` 忽略，不会提交到仓库。

### 3. 构建向量库

```bash
python -m rag.vector_store
```

该命令读取 `data/` 下的 `txt/pdf` 文档，按章节切分后写入 `chroma_db/`。更新文档后需删除 `chroma_db/` 和 `md5.txt` 再重建，避免旧 chunk 残留。

### 4. 启动

```bash
# Streamlit UI
streamlit run app.py

# 或 FastAPI + SSE
python -m api
# uvicorn api.main:app --reload --port 8000
```

首次使用 RAG 会下载 `BAAI/bge-reranker-base`（约 1GB）；不需要重排时可在 `config/rag.yml` 设置 `rerank_enabled: false`。

数据源默认是 `auto`：存在 `data/incidents/` 录制数据时走 replay，否则使用内置 fixture。也可以显式设置：

```bash
AIOPS_DATA_SOURCE_MODE=fixture python -m eval.run_eval
AIOPS_DATA_SOURCE_MODE=replay AIOPS_REPLAY_INCIDENT=<id> python -m eval.run_incident_eval --incident <id>
```

### 5. 可选：LangSmith

```bash
cp config/observability.example.yml config/observability.yml
# 填写 langsmith.api_key，或使用 LANGSMITH_API_KEY 环境变量
```

## 📊 评测

项目自带五类离线评测，指标、数据集和报告都是可重复的：

| 评测 | 规模 | 当前基线 |
|---|---:|---|
| Agent 端到端（golden） | 77 条 | 通过率 100%，Router 98.7%，工具召回/精确率 100%，p50 5.4s / p95 9.7s |
| RAG 检索（retrieval-only） | 44 条 | Recall@5 100%，MRR 0.912，nDCG@5 0.935，Hit@1 84.6% |
| RAG 生成与引用 | 44 条 | 引用有效率/覆盖率 100%，期望来源被引用率 97.4% |
| 失败模式 | 9 条 | 9/9 PASS，降级说明/无编造 100% |
| 事故级回放 | 5 条 | 5/5 PASS，根因/故障类型/证据覆盖 100% |
| 多轮上下文 A/B | 20 轮 | 主链路输入 tokens -41%，p95 -53%，事实召回 100% |

```bash
# 只校验数据集，不调用模型
python -m eval.run_eval --dry-run
python -m eval.run_rag_eval --dry-run

# 真实评测（需要 DEEPSEEK_API_KEY）
python -m eval.run_eval
python -m eval.run_rag_eval
python -m eval.run_rag_eval --retrieval-only
python -m eval.run_multi_turn_eval
```

- `--legacy-agent`：旧单 Agent A/B；`--fail-under-router`：Router 门禁。
- `--hybrid-off` / `--rewrite-off`：关闭 BM25 / 查询改写的消融对比。
- 事故级评测使用 `AIOPS_DATA_SOURCE_MODE=replay AIOPS_REPLAY_INCIDENT=<id>`，数据集见 `eval/datasets/incidents.jsonl`。

> 评测数据基于合成语料和 OpenTelemetry Demo 的故障录制，不代表真实生产数据。事故级回放依赖 `data/incidents/` 下的录制窗口（默认不提交），需先按 `deploy/README.md` 录制。

## 📁 目录结构

```text
.
├── agent/
│   ├── react_agent.py      # Agent 入口：Router / legacy 构图
│   ├── router.py           # 意图识别、槽位抽取、追问策略
│   ├── graph.py            # 父图 + 四个业务子图
│   ├── events.py           # 流式事件归一化
│   ├── context.py          # 滚动摘要 + 事实卡 + prompt 裁剪
│   ├── loop_guard.py       # 工具预算 / 重复调用抑制
│   ├── memory.py           # SQLite 会话库 + LangGraph checkpointer
│   └── tools/              # 工具定义、数据源、超时重试、中间件
├── rag/
│   ├── rag_service.py      # 检索总结服务
│   ├── hybrid_retriever.py # BM25 + RRF 融合
│   ├── query_rewriter.py   # 多概念查询改写
│   ├── reranker.py         # CrossEncoder 精排
│   ├── splitter.py         # 结构感知切分
│   └── vector_store.py     # 向量库构建与检索
├── api/                    # FastAPI + SSE
├── eval/
│   ├── datasets/           # golden / rag_qa / failure_modes / multi_turn / incidents
│   ├── metrics/            # 工具、检索、引用、槽位、失败模式指标
│   ├── runners/            # Agent / RAG / 事故 runner
│   └── run_*.py            # 评测入口
├── prompts/                # Router / 子图 / 摘要 / 改写提示词
├── config/                 # YAML 配置（模板 + 本地覆盖）
├── data/                   # 合成运维 SOP 语料
├── deploy/                 # OTel Demo 故障录制栈 + runbook
├── scripts/                # 故障录制 / 监控连通性检查
├── docs/images/            # README 截图
├── app.py                  # Streamlit UI
└── requirements.txt
```

## ✅ 自检

大部分模块提供不依赖 API Key 的自检脚本：

```bash
# Agent / Router / 事件 / 图结构
python -m agent.tests.test_router
python -m agent.tests.test_events
python -m agent.tests.test_graph_router

# 多轮记忆 / 上下文 / 工具超时 / LoopGuard / 数据源
python -m agent.tests.test_conversation_store
python -m agent.tests.test_context
python -m agent.tests.test_resilience
python -m agent.tests.test_loop_guard
python -m agent.tests.test_data_source

# RAG 混合检索 / 查询改写
python -m rag.tests.test_hybrid
python -m rag.tests.test_query_rewrite

# 评测指标 / API / UI 冒烟
python -m eval.tests.test_metrics
python -m eval.tests.test_failure_metrics
python -m api.tests.test_api
python -m agent.tests.test_app_smoke
```

## ⚙️ 关键配置

| 文件 | 说明 |
|---|---|
| `config/model.example.yml` | DeepSeek Key、base_url、streaming、超时与重试；复制为 `model.yml` |
| `config/agent.yml` | Router、上下文治理、工具超时、LoopGuard、数据源 |
| `config/rag.yml` | 模型、embeddings、reranker、混合检索、查询改写 |
| `config/chroma.yml` | Chroma 目录、切分参数、知识库路径 |
| `config/prompts.yml` | 各场景提示词路径 |
| `config/observability.example.yml` | LangSmith 配置模板 |

环境变量可覆盖数据源（优先级高于 YAML）：`AIOPS_DATA_SOURCE_MODE`、`AIOPS_REPLAY_DIR`、`AIOPS_REPLAY_INCIDENT`。

## ⚠️ 已知限制

- 当前是单进程、无鉴权的本地演示；生产需要鉴权、限流、多用户隔离和反向代理。
- `data/` 与 `data/incidents/` 中的演示数据均为合成/录制的测试数据，不含真实企业数据。
- `live` 模式需要按实际环境调整 PromQL / LogQL、标签映射和服务映射。
- SQLite 存储适合单机演示；多实例部署需替换为 Postgres/Redis 等共享存储。
- 生成中止/重试、报告跨轮保持等能力尚未实现。

## 📄 License

[MIT](LICENSE)
