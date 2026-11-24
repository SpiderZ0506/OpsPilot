# 真实故障遥测录制（OpenTelemetry Demo）

目标：用真实微服务 + 监控栈注入故障，录制 Prometheus / Alertmanager / Loki 窗口，
之后用 `data_source.mode=replay` 离线回放，供 Agent 做事故级分析。

验证环境：

- Windows 11 + WSL2 + Docker Desktop（兼容 Linux/macOS）
- OpenTelemetry Demo 3.1.0（Astronomy Shop）
- Prometheus 3.5.0、Alertmanager、Loki 3.5.0、Promtail 3.5.0
- 不启用 Grafana / Jaeger / OpenSearch / Kafka，减少内存占用；录制只需三个 HTTP API

## 0. 准备 Demo 源码与镜像

1. 获取 Demo 源码（默认放到 `$HOME/opentelemetry-demo`，可用 `DEMO_DIR` 覆盖）：
   ```bash
   git clone https://github.com/open-telemetry/opentelemetry-demo.git "$HOME/opentelemetry-demo"
   # 网络受限时可用 codeload：
   # curl -L -o demo.tar.gz https://codeload.github.com/open-telemetry/opentelemetry-demo/tar.gz/refs/heads/main
   # mkdir -p "$HOME/opentelemetry-demo"
   # tar -xzf demo.tar.gz -C "$HOME/opentelemetry-demo" --strip-components=1
   ```
2. 如果 Docker daemon 无法直连 Docker Hub / ghcr.io，用 `crane` 拉取镜像后 `docker load`：
   ```bash
   # 安装 crane（见 https://github.com/google/go-containerregistry）
   # 需要代理时先 export HTTP_PROXY / HTTPS_PROXY
   bash deploy/otel-demo/pull_images.sh
   ```
   - `pull_images.sh` 支持 `CRANE`（crane 路径）、`TMP_IMAGES`（临时目录）、
     `HTTP_PROXY` / `HTTPS_PROXY` 环境变量；可重复执行，已有镜像会跳过。
   - 代理只影响镜像下载；应用/录制脚本不需要代理。

## 1. 组件与端口

| 组件 | 端口 | 说明 |
|---|---|---|
| Frontend（Envoy） | http://localhost:8080 | Astronomy Shop 页面 |
| Prometheus | http://localhost:9090 | OTLP receiver + 告警规则 |
| Alertmanager | http://localhost:9093 | `/api/v2/alerts` 供录制 |
| Loki | http://localhost:3100 | collector OTLP 日志 + Promtail stdout 日志；ruler 日志告警 |
| Promtail | http://localhost:9080 | 只采集 `checkout/payment/product-catalog/frontend` 的 stdout |
| flagd-ui | 随机主机端口 | `docker compose ps` 查看；故障通常直接改 flag 文件 |
| Load Generator | 随机主机端口 | 自动启动，默认 5 个 Locust 用户 |

录制栈只覆盖四个 agent 服务（`service_map.otel-demo.yml`）：

```
order-service      -> checkout
payment-service    -> payment
inventory-service  -> product-catalog
gateway-service    -> frontend
```

## 2. 启动 / 停止

```bash
# 启动核心 Demo + Prometheus/Alertmanager/Loki/Promtail
# --pull never：镜像已由 pull_images.sh 导入，禁止 daemon 再去被墙的仓库拉取
bash deploy/otel-demo/up.sh up -d --pull never

# 查看状态
bash deploy/otel-demo/up.sh ps

# 停止（保留数据卷）
bash deploy/otel-demo/up.sh down

# 完全清理（含 Prometheus/Loki 数据卷）
bash deploy/otel-demo/up.sh down -v
```

`up.sh` 会：

- 自动把 `RECORDING_DIR` 转成 Docker Desktop 可用的 Windows 路径；
- 把 `POSTGRES_IMAGE` 默认为 `postgres:18.6`；
- 给 collector 的 `memory_limiter` 打 WSL2 补丁（百分比 → `limit_mib: 320` /
  `spike_limit_mib: 100`，官方配置注释也建议这样做）。

启动后自检：

```bash
python -m scripts.verify_observability
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8080/
```

`verify_observability` 应输出 prometheus / alertmanager / loki 全部 OK。
首次启动 Demo 约 1~3 分钟；等 `/` 返回 200 且 Prometheus 能查到
`http_server_request_duration_seconds_count` 后再录制。

## 3. 录制一个故障窗口

```bash
bash deploy/otel-demo/record_window.sh \
  --incident payment-failure-20261123 \
  --flag paymentFailure --variant 100% --service payment-service \
  --baseline 180 --fault 360
```

流程：

1. 先复位 flag，确保 baseline 干净；
2. 启动 `scripts.record_incident.py`，默认 15s 轮询；
3. 采集 180s baseline 后，把 `demo.flagd.json` 的目标 flag 切到指定 variant，
   并往 `data/changes/<incident>.jsonl` 追加一条变更事件；
4. 故障保持 360s，录制自动结束（故障仍在窗口末尾，current 值可见）；
5. 录制结束后把 flag 复位为 `off`（恢复事件在 window_end 之后，不进入本次 changes）。

推荐三个窗口：

| incident | flag | variant | service | 预期现象 |
|---|---|---|---|---|
| `payment-failure-20261123` | `paymentFailure` | `100%` | `payment-service` | 支付 charge 失败、5xx/错误率升高、ServiceHighErrorRate |
| `payment-unreachable-20261123` | `paymentUnreachable` | `on` | `payment-service` | checkout 连接 `badAddress:50051` 失败，payment QPS 掉零，根因跨服务 |
| `product-catalog-lock-20261123` | `productCatalogLockContention` | `on` | `inventory-service` | 商品表 `ACCESS EXCLUSIVE` 锁，P95 延迟升高、ServiceHighLatency |

输出目录：

```
data/incidents/<incident>/
├── meta.json          # window_start/end、service_map、counts
├── alerts.jsonl       # Alertmanager /api/v2/alerts 去重后的事件
├── metrics.jsonl      # PromQL 瞬时值（qps/rt/error_rate/cpu/memory）
├── logs.jsonl         # Promtail -> Loki 的业务日志
├── changes.jsonl      # 窗口内的 flag 变更
└── topology.json
```

`data/incidents/` 已加入 `.gitignore`；日志可能包含 PII，不要提交。

### 告警口径

- Prometheus（`alerting-rules.yml`）：
  - `ServiceHighErrorRate`：HTTP 5xx / 新 gRPC 非 OK / 旧 gRPC 非 0 / spanmetrics ERROR
    四层回退，阈值 10%，`for: 1m`；
  - `ServiceHighLatency`：HTTP/新 gRPC > 2s 或旧 gRPC/spanmetrics > 2000ms，`for: 1m`；
    排除 checkout（基线 P95 本身 1~7s）与 load-generator。
  - 两条规则都只匹配记录服务：错误率 `checkout|payment|product-catalog|frontend`，
    延迟 `payment|product-catalog|frontend`，避免 recommendation 等基线噪声。
- Loki ruler（`loki-rules/fake/log-alerts.yml`）：每 15s 评估日志告警，补足
  span status 未置 ERROR 的场景：
  - `PaymentFailureLogs`：payment 日志出现 Payment request failed / Invalid token；
  - `PaymentUnreachableLogs`：checkout/frontend 日志出现 badAddress / connection refused /
    could not charge / failed to place order；
  - `ProductCatalogLockLogs`：product-catalog 日志出现 lock contention / ACCESS EXCLUSIVE。
  - 规则用 `sum(count_over_time(...))` 聚合掉流标签，再用 rule `labels` 指定
    `service_name`（例如 paymentUnreachable 的日志来自 frontend，但告警归到 payment），
    录制器按 `service_map` 反查 agent 服务名。

单独切换 flag（不录制时）：

```bash
python -I deploy/otel-demo/inject_fault.py \
  --flag-file "$DEMO_DIR/src/flagd/demo.flagd.json" \
  --changes-file data/changes/manual.jsonl \
  --flag paymentFailure --variant 100% --service payment-service
```

## 4. 回放与评测

回放不需要监控栈；读取 `data/incidents/<id>/` 即可。时间窗以 `meta.window_end`
作为“当前时刻”，所以“最近1小时/今天/本周/本月”仍然成立。

```bash
# 方式一：环境变量（推荐，不改配置）
AIOPS_DATA_SOURCE_MODE=replay \
AIOPS_REPLAY_INCIDENT=payment-failure-20261123 \
python -m eval.run_incident_eval --incident payment-failure-20261123

# 方式二：config/agent.yml
# data_source:
#   mode: replay
#   replay_incident: payment-failure-20261123

# 旧 golden/rag_qa 评测绑定 fixture 数值，跑它们时强制 fixture
AIOPS_DATA_SOURCE_MODE=fixture python -m eval.run_eval
AIOPS_DATA_SOURCE_MODE=fixture python -m eval.run_rag_eval
```

事故级评测数据集：`eval/datasets/incidents.jsonl`；指标：

- 根因准确率（回答是否点名期望服务）
- 故障类型准确率（失败/不可达/锁竞争等关键词）
- 证据覆盖率（metrics / logs / alerts / changes 类别）
- 工具召回/精确率
- 延迟与 token

报告写入 `eval/results/incident_eval_<incident>_<timestamp>.json/.md`。

## 5. 故障开关清单（节选）

`src/flagd/demo.flagd.json` 中的常用开关：

- `paymentFailure`（10%/25%/…/100%）：payment charge 按比例失败
- `paymentUnreachable`（on/off）：checkout 连接 `badAddress:50051`
- `productCatalogFailure`（on/off）：指定商品失败
- `productCatalogLockContention`（on/off）：商品表 ACCESS EXCLUSIVE 锁 30s
- `cartFailure`（10%…100%）：购物车失败
- `adFailure` / `adHighCpu` / `adManualGc`
- `emailMemoryLeak`、`intlShippingSlowdown`、`recommendationCacheFailure`
- `loadGeneratorFloodHomepage`

切换后 flagd 文件监听会热更新，通常几秒内生效。

## 6. 注意

- **旧评测集绑定 fixture 数值**（83%/78%/3.8%/428ms）。跑旧 golden 评测时设
  `AIOPS_DATA_SOURCE_MODE=fixture`；录制回放应使用事故级用例。
- `mode: live` 不会回退 fixture；连接失败时工具返回空，避免把假数据当生产数据。
- 录制脚本只读监控 API，不执行任何运维动作；生产接入仍需 RBAC、审计和人工确认。
- 日志有两条链路：
  - Go 服务（checkout/product-catalog）用 `otelslog`，只导出 OTLP；collector 的
    `otlphttp/loki` 负责转发，`transform/loki_clean` 在导出前清空非索引属性。
  - payment/frontend 主要写 stdout；Promtail 采集后同样打上 `service_name` 标签。
  录制查询统一用 `{service_name="<service>"}`，两条链路都能命中。
- Loki 3.5 会周期性打印 `negative structured metadata bytes received`；这是计数类
  错误日志，不影响日志落库（真正拒收会报 `structured metadata ... disallowed`）。
  出现后者时检查 `limits_config.allow_structured_metadata` 与 collector 的
  `transform/loki_clean`。
- Loki ruler 已验证：3 条日志告警规则加载、health ok，经 Alertmanager 进入录制；
  `PaymentFailureLogs` 曾在旧日志滑出 2m 窗口前短暂 pending，属正常。
- Promtail 依赖 Docker socket 与 `/var/lib/docker/containers`，并以 root 运行；
  只采集四个业务容器，避免把 promtail/loki 自身日志采成反馈环。
- Loki 默认限流 4MB/s；本配置放宽到 16MB/s（`loki-config.yaml`）。如果出现
  429，先检查 `docker logs promtail` 与 `docker logs loki`。
- 修改 `compose.recording.yaml`、Prometheus/Loki/Promtail/collector 配置后需要重启对应容器：
  `bash deploy/otel-demo/up.sh restart prometheus loki promtail otel-collector`。
- 本事故集只配置错误率与延迟告警；容器 CPU 指标照常录制，但 Demo 的 payment 常态
  超过 100%（多核），CPU 告警会持续误报，故不启用。
- 如果 Docker daemon 直连镜像仓库不稳定，建议统一走 `pull_images.sh`
  （crane + 可选代理），避免 `docker compose pull` 卡在拉取阶段。

## 7. 示例录制记录

| incident | flag | window (UTC+8) | metrics | alerts | logs | changes | 关键信号 |
|---|---|---|---:|---:|---:|---:|---|
| `payment-failure-20261123` | `paymentFailure=100%` | 21:30:37–21:39:39 | 720 | 2 | 96 | 1 | payment error_rate 0→25→100%，`ServiceHighErrorRate`(payment/checkout)，payment 日志 `Payment request failed. Invalid token` |
| `payment-unreachable-20261123` | `paymentUnreachable=on` | 21:41:05–21:50:08 | 720 | 2 | 32 | 1 | `PaymentUnreachableLogs`(payment) + `ServiceHighErrorRate`(checkout)；gateway 日志 `Checkout failed to place order` / `code = Unavailable ... name resolver error` |
| `product-catalog-lock-20261123` | `productCatalogLockContention=on` | 21:52:43–22:01:45 | 720 | 4 | 206 | 1 | `ProductCatalogLockLogs`(inventory) + `ServiceHighLatency`(frontend 4.3s / inventory 10s) + `ServiceHighErrorRate`(inventory 12.99%)；inventory 日志 `lock contention / ACCESS EXCLUSIVE`，gateway 大量 `DEADLINE_EXCEEDED` |

- `payment-failure` 场次未启用 Loki ruler；Prometheus 的 spanmetrics 错误率分支已能触发错误告警。
- `payment-unreachable` 起启用 Loki ruler：`PaymentUnreachableLogs` 的 `service_name`
  在规则标签里指定为 `payment`，录制器按 `service_map` 反查为 `payment-service`。
- 事故评测：`payment-failure-20261123` 的 `inc-pay-001` / `inc-pay-002` 均 PASS
  （根因/故障类型/证据/工具 100%，8.5s / 7.5s）。
- 事故评测：`python -m eval.run_incident_eval --incident payment-unreachable-20261123`
  → 2/2 PASS（根因/故障类型/证据 100%，工具召回 100%/精确率 75%，p50 8.0s，23651/2114 tokens）。
- 事故评测：`python -m eval.run_incident_eval --incident product-catalog-lock-20261123`
  → 1/1 PASS（根因/故障类型/证据 100%，工具召回 100%/精确率 75%，7.2s，10042/949 tokens）。
- 评测报告写入 `eval/results/`（该目录默认不提交）。
