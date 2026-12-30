# OpsPilot FastAPI + SSE

复用现有的 `ReactAgent` 与 `ConversationStore`，并用 Bearer token 身份和 SQLite `owner_id` 隔离 API 会话。新增 `/runs` 使用 PostgreSQL 持久化 Agent 任务、状态和 SSE 事件，由独立 worker 执行。

## 身份认证与用户隔离

API 会话及任务接口（`/conversations*`、`/chat`、`/runs*`）必须携带 Bearer token。服务端通过 `API_BEARER_TOKENS` 将 token 映射到稳定的用户 ID；请求体中的 `user_id` 仅为旧客户端兼容字段，会被忽略。

PowerShell 启动示例（使用至少 32 个随机字符的独立 token，勿提交到仓库）：

```powershell
$apiToken = python -c "import secrets; print(secrets.token_urlsafe(32))"
$apiTokens = @{}
$apiTokens[$apiToken] = 'user-1'
$env:API_BEARER_TOKENS = ConvertTo-Json -InputObject $apiTokens -Compress
$env:API_CORS_ORIGINS = 'http://localhost:3000'
python -m api
```

新增用户时生成另一个 token，在同一 JSON 映射中写入其用户 ID（例如 `{"<token-a>":"alice","<token-b>":"bob"}`），然后重启服务。用户 ID 是持久化归属标识，不应分配给不同的人。只向对应用户分发其 token，不分发整份服务端映射。

客户端请求添加 `Authorization: Bearer <token>`，也可在 `/docs` 的 Authorize 中填入 token。未配置或配置非法时接口 fail-closed（503）；缺失或无效凭证返回 401。`/health`、根路径和 OpenAPI 文档不需要凭证。撤销 token：从映射删除；轮换 token：替换凭证但保持用户 ID，再重启服务，原会话仍归该用户。

会话所有者在创建时写入数据库；列表、读取、改名及聊天追加消息均按已认证用户过滤。跨用户和旧的无所有者本地会话统一返回 404。SQLite 表会自动升级新增可空 `owner_id` 列，旧数据保持归属为空并只供本地 Streamlit 会话存储接口读取。

存储层省略 `owner_id` 只访问归属为空的本地会话，不是管理员权限。Streamlit 继续作为本地单用户入口，不展示、修改或删除 API 用户会话；本次没有给 Streamlit 增加登录页。会话 ID 由服务端生成，进入 Agent 前校验归属，`thread_id` 继续等于该会话 ID；请求 metadata 不能覆盖身份或追踪关联字段。

## 启动

```bash
conda activate aiops
# 在仓库根目录执行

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

## 持久化 Agent runs

`/chat` 保留为原有同步流式兼容入口。新任务使用 `/runs`，API 先持久化任务，再由单独的 worker 执行。任务和事件保存在 PostgreSQL；会话文本和 LangGraph checkpoint 仍保存在现有 SQLite 数据库。

本地启动 PostgreSQL：

```powershell
docker compose -f deploy/backend.compose.yml up -d postgres
$env:DATABASE_URL = 'postgresql://opspilot:opspilot-local-only@127.0.0.1:5432/opspilot'
```

Compose 使用 PostgreSQL 18.6，并挂载 `/var/lib/postgresql` 数据目录；该镜像已用于本仓库的 OpenTelemetry Demo 环境。

安装 `requirements.txt` 后，在两个终端分别启动 API 与 worker。每个终端都需要设置自己的 `DATABASE_URL` 环境变量；API 终端还要按上面的身份认证说明设置 `API_BEARER_TOKENS`：

```powershell
$env:DATABASE_URL = 'postgresql://opspilot:opspilot-local-only@127.0.0.1:5432/opspilot'
python -m api
```

```powershell
$env:DATABASE_URL = 'postgresql://opspilot:opspilot-local-only@127.0.0.1:5432/opspilot'
python -m api.worker
```

API 启动时会创建缺失的 run 表。`DATABASE_URL` 未配置时，旧端点仍可使用，`/runs` 返回 503。该 Compose 密码仅用于本机开发，不应用于共享或生产环境。

创建任务时可以传已有会话 ID。创建新会话时，API 会先生成会话并写入用户消息，然后将任务排入 PostgreSQL：

```powershell
curl.exe -X POST http://127.0.0.1:8000/runs `
  -H "Authorization: Bearer <token>" `
  -H "Idempotency-Key: incident-20261214-001" `
  -H "Content-Type: application/json" `
  -d '{"message":"分析 order-service 最近1小时的异常"}'
```

响应包含 `run_id`、`conversation_id` 和 `events_url`。随后可调用：

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/runs` | 创建持久化任务，返回 202；支持 `Idempotency-Key` |
| GET | `/runs/{run_id}` | 查询任务状态和结果 |
| GET | `/runs/{run_id}/events` | 订阅持久化 SSE 事件；重连时发送 `Last-Event-ID` |
| POST | `/runs/{run_id}/cancel` | 取消排队任务或请求运行中任务协作式停止 |

`/runs` 的事件按 run 独立递增序号写入 PostgreSQL。客户端重连时发送上次收到的 `Last-Event-ID`，服务端从下一条事件继续推送。任务状态包括 `preparing`、`queued`、`running`、`succeeded`、`failed` 和 `cancelled`。复用同一用户和同一 `Idempotency-Key`、且请求内容相同，会返回原任务；用相同 key 发送不同内容会返回 409。

worker 使用 PostgreSQL `FOR UPDATE SKIP LOCKED` 领取任务，并通过租约心跳标识运行中的任务。租约过期的任务会标为失败，避免自动重放 LangGraph SQLite checkpoint 导致同一用户消息被重复执行。当前每个 worker 顺序执行任务；Agent checkpoint 与会话仍是 SQLite，因此 API 与 worker 需要访问同一项目数据目录，建议先在同一台主机运行。多 worker/多主机部署前需要把会话与 LangGraph checkpoint 一并迁到共享数据库，并增加同一会话的并发控制。

任务状态和会话消息分别写入 PostgreSQL 与 SQLite，两个存储之间没有分布式事务。进程若在任务预留与会话准备之间退出，worker 会把超时的 `preparing` 任务标为失败；可能留下已写入的用户消息。此版本将该边界显式保留，后续统一存储后再消除跨库一致性窗口。

取消是协作式的。worker 在 Agent 事件边界检查取消标志；正在进行的模型请求或同步工具调用返回前，取消不会立即中断底层 I/O。

## 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/conversations` | 当前用户的会话列表（Bearer token） |
| POST | `/conversations` | 为当前用户创建空会话（Bearer token） |
| GET | `/conversations/{id}` | 当前用户的会话详情（含消息，Bearer token） |
| PATCH | `/conversations/{id}` | 修改当前用户的会话标题（Bearer token） |
| POST | `/chat` | SSE 流式对话（Bearer token） |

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
curl http://127.0.0.1:8000/conversations \
  -H "Authorization: Bearer <token>"

# 流式对话（-N 关闭 curl 缓冲）
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"message":"分析 order-service 最近1小时的异常"}'

# 指定已有会话
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"message":"那 payment-service 呢？","conversation_id":"<conversation-id>"}'
```

`POST /chat` 不传 `conversation_id` 时会自动创建会话；首条用户消息会原子落库。

## 自检

```bash
python -m api.tests.test_api
```

使用 `FakeAgent` 模拟 token/tool/final 事件，不需要 DeepSeek Key，也不会调用真实模型。

自检覆盖认证失败、错误配置关闭访问、跨用户读写拒绝、伪造 user_id/metadata、会话续聊与 thread_id、旧会话隔离、token 撤销/轮换以及 CORS/OpenAPI；旧库迁移和存储层授权另运行 `python -m agent.tests.test_conversation_store`。

## 设计说明

- `thread_id` 使用已完成归属校验的 `conversation_id`；API 与 Streamlit 共享 SQLite 文件，但会话数据按归属隔离。认证针对 API 会话，不涉及监控数据按服务的细粒度授权。
- `stream_chat()` 把 `ReactAgent.execute_stream_events()` 的事件映射成 SSE：
  - `route` → 意图/槽位识别结果
  - `token` → `event: token`
  - `tool_start` / `tool_end` → 工具进度；`tool_end.skipped=true` 表示被 loop guard 拦截，
    `[TOOL_TIMEOUT]` / `[TOOL_ERROR]` 结果会带 `ok=false`；`rag_summarize` 还可能有 `sources`
  - `final` → 最终文本
- 用户消息在开始流式前落库；assistant 消息在 `final` 后落库。客户端断开时，`finally` 会尽量保存已生成的部分回答。
- 当前使用静态 Bearer token allowlist，适合个人项目演示和内部受控环境；生产多用户应接入 OIDC/OAuth2、短期凭证与轮换、限流、HTTPS 和集中式数据库。CORS 通过 `API_CORS_ORIGINS` 限定，默认仅 localhost 前端。
- `/chat` 客户端断开后，后台线程仍会继续生成。`/runs` 客户端断开不影响后台任务，使用取消接口可请求 worker 在事件边界停止。
- 首次触发 RAG 查询会加载/下载 reranker 模型；可把 `config/rag.yml` 的 `rerank_enabled` 设为 `false` 跳过。
