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

项目覆盖从交互界面、Agent 编排、RAG 检索、遥测数据接入、可观测性到离线评测的完整链路，可以在本地对比提示词、模型和工具调用策略。

## ✨ 项目亮点

- **意图路由 + 子图工具裁剪**：`route_intent` 用结构化输出判断意图、抽取槽位；缺槽位/未知服务/低置信度时先追问，不盲目调用工具。每个子图只注册相关工具，减少“到处试探”。
- **混合检索 RAG**：结构感知切分 → 查询改写 → 向量召回 + BM25 召回 → RRF 融合 → BGE CrossEncoder 精排 → 带引用的回答，失败自动回退。
- **可切换的遥测数据源**：同一套工具协议支持 `fixture`（内置演示数据）、`replay`（录制故障窗口离线回放）和 `live`（Prometheus / Alertmanager / Loki 实时查询）。
- **多服务故障分析**结合服务拓扑、变更和同一时间窗口内的告警、指标与日志，区分根因服务和受影响服务，检查回滚与恢复证据。可使用 OpenTelemetry Demo 在本地模拟故障。
- **多轮会话与上下文治理**：SQLite 持久化会话和 LangGraph checkpoint；长会话做滚动摘要 + 确定性事实卡 + 单轮 prompt 裁剪。
- **稳定性护栏**：工具超时/重试、`[TOOL_TIMEOUT]`/`[TOOL_ERROR]` 降级约定、单轮工具预算、重复调用抑制和 `recursion_limit`。
- **Streamlit 与 FastAPI** 共用 Agent。Streamlit 提供本地对话、工具轨迹与会话管理。API 使用 Bearer token 隔离用户会话，支持流式对话和可恢复订阅的后台任务。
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
    API -->|/chat| RA
    API -->|/runs| PG[(PostgreSQL<br/>任务和事件)]
    PG --> W[Worker]
    W --> RA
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
- 排查跨服务故障时，`incident_analysis` 可以用 `fetch_service_topology` 查上下游，再用 `fetch_report_data` 逐个核对服务。若入口和相邻服务合计不超过 4 个，`agent/incident_scope.py` 会根据本轮成功返回的数据提醒 Agent 补查遗漏的服务。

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
| 服务端 | FastAPI、SSE、SQLite（会话和 checkpoint）、PostgreSQL（可选的后台任务和事件） |
| 前端 | Streamlit |
| 可观测性 | LangSmith、结构化日志（trace/conv/user） |
| 评测 | 自研 runner + 指标（工具、检索、引用、槽位、失败模式、事故） |

## 🚀 快速开始

### 1. 安装

```bash
git clone https://github.com/SpiderZ0506/OpsPilot.git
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

# 或按 api/README.md 配置 API_BEARER_TOKENS 后启动 FastAPI
python -m api
# uvicorn api.main:app --reload --port 8000
```

本地使用 Streamlit 无需配置 API 身份。访问 `/conversations`、`/chat` 和 `/runs` 时，客户端需要发送 `Authorization: Bearer <token>`。请先按 [API 使用说明](api/README.md) 设置 `API_BEARER_TOKENS`，否则受保护的接口会返回 503。

`/chat` 直接返回 SSE 事件。要让任务在客户端断开后继续运行，可按 [后台任务部署说明](api/README.md#持久化-agent-runs) 启动 PostgreSQL，给 API 和 worker 配置相同的 `DATABASE_URL`，再运行 `python -m api.worker`。通过 `POST /runs` 创建任务，凭 `Last-Event-ID` 续订事件，也可以请求取消任务。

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

[评测框架](eval/README.md)覆盖 Agent 工具调用、RAG 检索与引用、多轮上下文、失败模式和事故分析。事故用例定义了期望的根因、证据来源、影响范围和恢复条件。可以先校验用例格式，再根据需要准备本地数据。

```bash
# 只校验数据集，不调用模型
python -m eval.run_eval --dry-run
python -m eval.run_rag_eval --dry-run
python -m eval.run_multi_turn_eval --dry-run
python -m eval.run_incident_eval --dry-run

# 真实评测（需要 DEEPSEEK_API_KEY）
python -m eval.run_eval
python -m eval.run_rag_eval
python -m eval.run_rag_eval --retrieval-only
python -m eval.run_multi_turn_eval
```

- `--legacy-agent`：旧单 Agent A/B；`--fail-under-router`：Router 门禁。
- `--hybrid-off` / `--rewrite-off`：关闭 BM25 / 查询改写的消融对比。
- 事故级评测使用 `AIOPS_DATA_SOURCE_MODE=replay AIOPS_REPLAY_INCIDENT=<id>`，数据集见 `eval/datasets/incidents.jsonl`。

仓库只包含用例定义和生成脚本。要运行事故回放，请先按 [OpenTelemetry Demo 指南](deploy/README.md) 在本地生成对应的 `data/incidents/<id>/`。录制、变更事件、评测报告和模型权重均保留在本地。

要在没有录制和模型密钥的环境下比较工具选择策略，可使用 [策略实验框架](eval/harness/README.md) 生成合成场景。它支持固定顺序、拓扑优先、随机策略、最优规划及 PPO 训练。

```bash
python -m eval.harness.synthesize
python -m eval.harness.run_policy_eval --compare --dataset eval/datasets/synthetic_incidents.jsonl --data-dir eval/harness/scenarios
```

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
├── api/                    # FastAPI、鉴权、SSE、PostgreSQL 任务和 worker
├── eval/
│   ├── datasets/           # golden / rag_qa / failure_modes / multi_turn / incidents
│   ├── metrics/            # 工具、检索、引用、槽位、失败模式和证据归因指标
│   ├── harness/            # 合成场景生成、工具选择策略和 PPO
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
python -m agent.tests.test_incident_scope

# RAG 混合检索 / 查询改写
python -m rag.tests.test_hybrid
python -m rag.tests.test_query_rewrite

# 评测指标 / API / UI 冒烟
python -m eval.tests.test_metrics
python -m eval.tests.test_failure_metrics
python -m eval.tests.test_incident_metrics
python -m eval.harness.tests.test_incident_env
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

- Streamlit 适合本地单用户使用。API 使用静态 Bearer token 识别会话所有者，尚未实现按监控资源划分的访问控制。
- `live` 模式需要按实际环境调整 PromQL / LogQL、标签映射和服务映射。
- API 和 worker 需要访问同一份 SQLite 会话库和 checkpoint。建议在同一台主机运行，跨主机部署前需迁移共享存储并处理同一会话的并发写入。
- `/runs` 使用协作式取消，正在进行的模型或工具调用可能要等到下一个事件边界才会停止。

## 📄 License

[MIT](LICENSE)
