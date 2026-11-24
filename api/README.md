# OpsPilot FastAPI + SSE

独立的服务层，复用 `ReactAgent` 与 `ConversationStore`，不影响 Streamlit 与 Agent 核心。

## 启动

```bash
conda activate aiops
# 在项目根目录执行

# 方式一
python -m api

# 方式二
uvicorn api.main:app --reload --port 8000
```

默认监听 `127.0.0.1:8000`，可通过环境变量覆盖：

```bash
API_HOST=0.0.0.0 API_PORT=8000 python -m api
```

OpenAPI 文档：<http://127.0.0.1:8000/docs>

## 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/conversations` | 会话列表 |
| POST | `/conversations` | 创建空会话 |
| GET | `/conversations/{id}` | 会话详情（含消息） |
| PATCH | `/conversations/{id}` | 修改标题 |
| POST | `/chat` | SSE 流式对话 |

## SSE 事件

`POST /chat` 返回 `text/event-stream`，事件顺序大致为：

```text
event: meta        {conversation_id, trace_id, user_id}
event: route       {intent, action, confidence, service_name, time_range, missing_slots}
event: token       {content}
event: tool_start  {name, args}
event: tool_end    {name, ok, skipped?}   # skipped=true 表示被 loop guard 拦截；sources? 仅 rag_summarize
event: final       {content, usage?}
event: done        {conversation_id, trace_id}
```

异常时：

```text
event: error       {message}
event: done        {conversation_id, trace_id}
```

## curl 示例

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 会话列表
curl http://127.0.0.1:8000/conversations

# 流式对话（-N 关闭 curl 缓冲）
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"分析 order-service 最近1小时的异常"}'

# 指定已有会话
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"那 payment-service 呢？","conversation_id":"<conversation-id>"}'
```

`POST /chat` 不传 `conversation_id` 时会自动创建会话；首条用户消息会原子落库。

## 自检

```bash
python -m api.tests.test_api
```

使用 `FakeAgent` 模拟 token/tool/final 事件，不需要 DeepSeek Key，也不会调用真实模型。

## 设计说明

- `thread_id` 直接使用 `conversation_id`，与 Streamlit 侧共享同一套 LangGraph checkpoint 和 SQLite 会话库。
- `stream_chat()` 把 `ReactAgent.execute_stream_events()` 的事件映射成 SSE：
  - `route` → 意图/槽位识别结果
  - `token` → `event: token`
  - `tool_start` / `tool_end` → 工具进度；`tool_end.skipped=true` 表示被 loop guard 拦截，
    `[TOOL_TIMEOUT]` / `[TOOL_ERROR]` 结果会带 `ok=false`；`rag_summarize` 还可能有 `sources`
  - `final` → 最终文本
- 用户消息在开始流式前落库；assistant 消息在 `final` 后落库。客户端断开时，`finally` 会尽量保存已生成的部分回答。
- 当前是单进程、无鉴权的本地演示：CORS 允许所有来源；生产需要鉴权、限流、多用户隔离、Postgres/Redis、反向代理和 HTTPS。
- 当前不支持强制中止生成；客户端断开后后台线程会继续跑完当前 Agent 任务并保存结果。
- 首次触发 RAG 查询会加载/下载 reranker 模型；可把 `config/rag.yml` 的 `rerank_enabled` 设为 `false` 跳过。
