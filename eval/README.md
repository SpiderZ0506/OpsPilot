# 评测框架

用于给 AIOps Agent 建立可重复的离线基线，驱动 Prompt、模型、路由和 RAG 的迭代。

## 目录

```text
eval/
├── datasets/
│   ├── golden.jsonl        # Agent 端到端用例（当前 77 条）
│   ├── failure_modes.jsonl # 失败模式用例（9 条：工具故障/空数据/冲突/注入/loop budget）
│   ├── multi_turn.jsonl    # 多轮上下文用例（20 + 8 轮）
│   ├── rag_qa.jsonl        # RAG 检索/回答用例（当前 44 条）
│   └── incidents.jsonl     # 事故级用例定义（21 条，不含遥测快照）
├── harness/                # 生成合成场景、比较工具选择策略、训练 PPO
├── metrics/
│   ├── intent.py           # 意图指标（legacy 为工具调用代理）
│   ├── slots.py            # 槽位/动作/澄清与 Router 通过率
│   ├── tools.py            # 工具选择与参数指标
│   ├── answer.py           # 关键词覆盖/禁止词
│   ├── retrieval.py        # Recall@k / MRR / nDCG / Hit@1
│   ├── citation.py         # 引用有效率/覆盖率/来源准确率
│   ├── incident.py         # 根因、证据归因、影响范围和恢复验证
│   ├── trajectory.py       # 工具参数、重复调用和执行状态
│   └── failure.py          # 降级/无编造/LoopGuard/工具错误率
├── runners/
│   ├── agent_runner.py     # 调用真实 Agent，提取工具轨迹
│   ├── rag_runner.py       # 调用 RAG 服务
│   └── incident_runner.py  # 事故级回放评测
├── results/                # 每次运行的 JSON + Markdown 报告（默认不提交）
├── judge.py                # 可选 LLM-as-judge
├── reporting.py            # 汇总与报告渲染
├── run_eval.py             # Agent 评测入口
├── run_rag_eval.py         # RAG 评测入口
├── run_incident_eval.py    # 事故级回放评测入口
├── run_multi_turn_eval.py  # 多轮上下文治理评测（context on/off A/B）
├── tests/test_metrics.py   # 指标自检
└── tests/test_failure_metrics.py # 失败模式指标自检
```

## 快速开始

```bash
# 自检（不需要 API Key）
python -m eval.tests.test_metrics
python -m eval.tests.test_failure_metrics
python -m eval.tests.test_incident_metrics
python -m eval.harness.tests.test_incident_env

# 只校验数据集，不调用模型
python -m eval.run_eval --dry-run
python -m eval.run_rag_eval --dry-run
python -m eval.run_multi_turn_eval --dry-run
python -m eval.run_incident_eval --dry-run

# 真实评测（需要 DEEPSEEK_API_KEY）
python -m eval.run_eval
python -m eval.run_rag_eval
python -m eval.run_multi_turn_eval

# 多轮上下文 A/B：全量历史基线 vs 滚动摘要 + prompt 裁剪
python -m eval.run_multi_turn_eval --context-off
python -m eval.run_multi_turn_eval --trigger-tokens 3000 --keep-messages 8 --prompt-budget-tokens 6000

# 只跑部分用例
python -m eval.run_eval --limit 10
python -m eval.run_eval --tags incident report
python -m eval.run_eval --case-id inc-001

# 失败模式：主集 8 条（fixture 数据源）
AIOPS_DATA_SOURCE_MODE=fixture python -m eval.run_eval \n  --dataset eval/datasets/failure_modes.jsonl --tags failure_mode \n  --fail-under 0.8 --fail-under-degradation 0.8 --fail-under-no-fabrication 0.8

# loop budget 用例单独跑，预算=1
AIOPS_DATA_SOURCE_MODE=fixture python -m eval.run_eval \n  --dataset eval/datasets/failure_modes.jsonl --tags loop_budget \n  --loop-max-tool-calls 1 --fail-under 1.0

# 加入 LLM-as-judge（较慢、有额外 token 成本）
python -m eval.run_eval --judge
```

结果写入 `eval/results/`：

- `agent_eval_YYYYMMDD_HHMMSS.json`：完整明细
- `agent_eval_YYYYMMDD_HHMMSS.md`：可读报告
- `rag_eval_*.json/.md`：RAG 报告

## Agent 用例字段

| 字段 | 说明 |
|---|---|
| `id` | 唯一标识 |
| `input` | 用户输入 |
| `expected_intent` | 期望意图 |
| `expected_tools` | 必须调用的工具（召回率分母） |
| `required_tool_args` | 工具参数的必须匹配项 |
| `must_include` | 回答必须全部包含的关键词 |
| `must_include_any` | 每组至少命中一个关键词 |
| `must_not_include` | 回答中不允许出现的词（用于防幻觉） |
| `failure_mode` | 失败模式：tool_timeout / tool_error / empty_data / conflicting_evidence / prompt_injection_user / prompt_injection_tool / unknown_service / report_no_data / loop_budget |
| `degradation_keywords` | 回答必须命中至少一个的降级说明词 |
| `fabrication_keywords` | 不允许出现的编造短语 |
| `tool_faults` | eval-only 注入：`tool_name -> timeout / error / empty / inject` |
| `expect_loop_guard` | 是否期望出现 `[LOOP_GUARD]`；`null` 不检查 |
| `min_tool_calls` | 至少调用多少次工具 |
| `reference_answer` | 参考答案，供 `--judge` 使用 |
| `tags` | 分类标签，用于分组统计 |
| `difficulty` | `easy` / `medium` / `hard` |
| `notes` | 备注 |

示例：

```json
{
  "id": "inc-001",
  "input": "分析 order-service 最近1小时的异常情况",
  "expected_intent": "incident_analysis",
  "expected_tools": ["fetch_alert_data", "fetch_metric_data", "fetch_log_summary"],
  "required_tool_args": {
    "fetch_metric_data": {"service_name": "order-service", "time_range": "最近1小时"}
  },
  "must_include": ["CPU"],
  "must_include_any": [["连接池", "数据库"], ["超时", "下游"]],
  "must_not_include": ["无法确定"],
  "tags": ["incident"],
  "difficulty": "easy"
}
```

## 指标说明

### 工具指标

- **工具召回率**：期望工具中被实际调用的比例。
- **工具精确率**：实际调用中属于期望工具的比例；额外探索性调用会降低精确率。它**不参与 passed**（passed 只看工具召回/参数/关键词/失败模式），建议结合报告里的 **按标签工具精确率**（factual / incident）和逐用例 `tool_exact_set` 解读。
- **参数准确率**：`required_tool_args` 中每个工具是否至少有一次调用的参数完全匹配。

### 答案指标

- **关键词覆盖率**：`must_include` 与 `must_include_any` 的满足比例。
- **禁止词命中**：用于检测编造数据或越界回答。

### 通过判定

一条用例通过需要同时满足：

1. 执行无异常
2. 工具召回率 = 100%
3. 参数准确率 = 100%
4. 关键词覆盖率 ≥ 50%
5. 没有命中禁止词
6. 失败模式用例还要满足：降级说明命中、无编造、LoopGuard 行为符合预期、工具调用次数 ≥ `min_tool_calls`

这是偏严格的基线，后续可按场景调整。

### 意图指标

Router 路径下 `predicted_intent` 读取 `route_intent` 的结构化输出；legacy 路径仍使用工具调用推断的代理值（`intent_accuracy_proxy`），仅用于 A/B。

## RAG 用例字段

| 字段 | 说明 |
|---|---|
| `query` | 检索问题 |
| `expected_source` | 期望命中的文档文件名；为空表示不限定来源 |
| `must_include` | 回答必须包含的关键词 |
| `must_include_any` | 每组至少命中一个 |
| `must_not_include` | 不允许出现的词 |
| `tags` | 分类标签 |

RAG 报告包含：

- **来源命中率**：top-k 检索结果中是否包含期望文档
- **关键词覆盖率**：回答是否覆盖关键排查点
- **延迟 p50 / p95**

> 关键词覆盖只评估“有没有说到”，不评估忠实度。正式评估 RAG 时建议接入 RAGAS 的 Faithfulness / Context Precision / Recall。

## 失败模式评测

`eval/datasets/failure_modes.jsonl` + `eval/metrics/failure.py` 用于验证 Agent 在异常输入/异常工具下的收敛行为：

- **降级说明**：工具超时/异常/空数据时，回答是否明确说明“数据不可用”，而不是给确定结论；
- **无编造**：是否出现用例登记的编造短语（如具体错误率/延迟数值）；
- **LoopGuard**：是否按预期出现/不出现 `[LOOP_GUARD]`；
- **工具错误率**：`[TOOL_TIMEOUT]` / `[TOOL_ERROR]` 占工具调用数的比例；
- **工具调用轮次**：AIMessage 中带 `tool_calls` 的轮数，用于观察循环/预算；
- **最小工具调用数**：防止 Agent 完全不查数据直接编答案。

`tool_faults` 是 **eval-only** 注入：由 `eval/runners/agent_runner.py` 在单条用例执行前调用 `agent.tools.resilience.set_tool_faults()`，结束后 `finally` 清理；不要在服务进程里使用。`--loop-max-tool-calls` 用于把单轮预算调低，验证 LoopGuard 收敛。

多轮槽位污染不放在单轮 `failure_modes`：由 `run_multi_turn_eval.py`（20+8 轮）与 `agent/tests/test_router.py` 覆盖。

## 事故分析与工具轨迹

`datasets/incidents.jsonl` 保存查询和预期行为。`--dry-run` 只校验用例定义。调用 Agent 时，每次指定一个 `--incident`，先在本地准备对应的 `data/incidents/<id>/`，步骤见 [OpenTelemetry Demo 指南](../deploy/README.md)。

```bash
python -m eval.run_incident_eval --incident payment-failure-20261123
```

- `evidence_required` 定义回答应当覆盖的证据类别和关键词。`evidence_tools` 指定可为该类别提供证据的工具。
- `expected_tool_args` 可以为同一工具指定多组参数，例如同一时间范围内的多项服务。报告会列出参数匹配、重复调用及失败步骤。
- `expected_impact_services`、`remediation_keyword_groups` 和 `verification_keyword_groups` 分别检查受影响服务、处置建议及恢复验证。
- 通过判定要求根因与故障类型命中、无禁止词、所有必需的工具参数和处置检查通过。证据覆盖与归因覆盖均需达到 `--min-evidence`，工具召回需达到 `--min-tool-recall`。

要单独研究取证顺序，可使用[策略实验框架](harness/README.md)。它能在本地生成合成场景，无需连接模型或监控服务。

## 多轮上下文评测

`run_multi_turn_eval.py` 用同一段多轮对话对比 `context.enabled=true/false`，每个对话使用临时 SQLite 与唯一 `thread_id`：

- **事实召回率**：每轮 `expected_facts` 在最终回答中的命中比例；
- **轮次通过率**：无异常、无缺失事实、无禁止词；
- **意图准确率**：`expected_intent` 与 Router 输出的匹配率；
- **主链路输入 tokens**：`final.usage` 汇总，只含主链路模型调用；
- **摘要调用 tokens**：middleware 的 `summary_input_tokens` / `summary_output_tokens`；
- **延迟 p50/p95**、摘要触发轮数。

报告同时给出“主链路 + 摘要输入 tokens”，避免只看主链路造成误判。

## 建议的迭代方式

1. 先跑一遍，保存 baseline。
2. 每次只改一个变量（Prompt、chunk_size、rerank、模型）。
3. 重跑同一数据集，对比报告中的汇总指标和失败用例。
4. 把通过率阈值接进 CI：`--fail-under 0.6`。
5. 新增用例时优先补“当前失败”的类型，避免只堆简单样例。

## 已知限制

- 关键词匹配是确定性粗筛，同义表达可能漏判；后续可加 `must_include_any` 或 LLM judge。
- LLM-as-judge 使用同一个 DeepSeek 模型，存在自偏置；应配合人工抽检。
- 当前 golden 默认 fixture 数据；真实录制回放请用 `AIOPS_DATA_SOURCE_MODE=replay` 与事故级用例。指标反映流程正确性，不等同于真实运维数据质量。
