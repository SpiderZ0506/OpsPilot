# 知识库语料说明（合成演示数据）

## 1. 这是什么

`data/` 下的运维 SOP 文档用于本项目的 RAG 演示与离线评测，覆盖常见告警的排查思路、止损手段和验证标准。

**重要说明：**

- 这些文档是**合成演示语料**，按公开的 SRE 实践、云原生与中间件官方文档整理，**不是任何公司的真实生产手册**。
- 文档中的阈值、命令和处置步骤仅用于演示与教学，**不可直接用于生产环境**。
- 真实落地时，知识来源应替换为企业内部的 Confluence / 工单系统 / CMDB / 变更平台，并配套文档 owner、审核流、版本号和生效范围。

## 2. 文档清单

| doc_id | 文件 | 主题 | 关联 mock 服务 | 标签 |
|---|---|---|---|---|
| sop-cpu-high-usage | `cpu_high_usage.txt` | CPU 使用率过高 | order-service | cpu, resource |
| sop-memory-high-usage | `memory_high_usage.txt` | 内存使用率过高 / OOM | order-service | memory, jvm |
| sop-disk-high-usage | `disk_high_usage.txt` | 磁盘使用率过高 / inode 耗尽 | inventory-service | disk, resource |
| sop-slow-response | `slow_response.txt` | 服务响应时间过长 | payment-service | latency |
| sop-service-unavailable | `service_unavailable.txt` | 服务不可用 | gateway-service | availability, incident |
| sop-db-connection-pool | `db_connection_pool_exhausted.txt` | 数据库连接池耗尽 | order-service | database, connection-pool |
| sop-downstream-timeout | `downstream_timeout_circuit_breaker.txt` | 下游调用超时与熔断降级 | payment-service | timeout, circuit-breaker |
| sop-redis-cache-hit-drop | `redis_cache_hit_rate_drop.txt` | Redis 缓存命中率下降 | inventory-service | redis, cache |
| sop-mysql-slow-query | `mysql_slow_query.txt` | MySQL 慢查询与索引缺失 | inventory-service | mysql, slow-query |

## 3. 文档元数据规范

每篇文档开头都有一段元数据，便于后续做 chunk 元数据、来源引用和版本管理：

```text
> **文档元数据（合成演示语料）**
> - doc_id: sop-xxx
> - source: synthetic-demo（参考公开资料整理）
> - version: 1.0
> - updated_at: 2026-10-26
> - applies_to: 适用环境
> - owner: demo-ops
> - status: synthetic
```

字段含义：

- `doc_id`：稳定标识，后续用于引用与去重。
- `source`：来源类型。当前统一为 `synthetic-demo`。
- `version`：文档版本；内容有实质修改时递增。
- `updated_at`：最后更新时间。
- `applies_to`：适用环境，避免把 Java 方案套到 Go 服务上。
- `owner`：文档责任人；演示项目统一为 `demo-ops`。
- `status`：`synthetic` 表示合成语料，生产语料应改为 `reviewed` 并记录审核人。

## 4. 如何新增或更新文档

1. 把 `.txt` 或 `.pdf` 放到 `data/` 顶层。`utils/file_handler.py` 只扫描顶层文件，不会递归子目录。
2. 重新建立索引：

```bash
conda activate aiops
# 在项目根目录执行
python -m rag.vector_store
```

3. **更新已有文档时不要直接增量入库。** 当前 `load_document()` 按文件 MD5 去重，且是“追加式”：
   - 文件内容变了，MD5 就变了，旧 chunk 不会被删除，会和新 chunk 同时留在向量库；
   - 要干净重建，必须删除 `chroma_db/` 和 `md5.txt` 后重新入库：

```bash
rm -rf chroma_db
rm -f md5.txt
python -m rag.vector_store
```

4. 当前检索配置：
   - 切分：`rag/splitter.py` 按 Markdown 标题切章节，`chunk_size=600`、`chunk_overlap=80`；
   - 召回：向量检索 20 条候选；
   - 精排：`BAAI/bge-reranker-base` 取 top 5（`config/rag.yml`，可用 `rerank_enabled: false` 关闭）；
   - 修改切分参数、嵌入模型或 rerank 模型后必须重建索引。
5. 首次启用 rerank 会下载 `BAAI/bge-reranker-base`（约 1GB）；离线环境请先预下载，或在 `config/rag.yml` 中关闭 rerank。

## 5. 文档写作规范

- 统一结构：告警定义 → 影响面 → 排查步骤 → 常见原因 → 止损与根因修复 → 验证标准 → 高危操作 → 相关告警 → 参考依据。
- 排查步骤写“看什么指标、什么日志、什么命令”，不要绑定某家云厂商的地域、日志主题或 SDK。
- 不写真实公司名、邮箱、电话、内部链接；演示语料统一使用中性描述。
- 高危命令必须标注风险和前置条件，例如删除数据卷、重启数据库、批量清理文件。
- 阈值要说明依据；生产阈值应来自 SLO、容量规划和历史基线，而不是拍脑袋。

## 6. 公开参考依据

以下资料用于整理语料，不是原文摘录：

- Google SRE Book：<https://sre.google/sre-book/table-of-contents/>
- Kubernetes 资源管理：<https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/>
- MySQL 8.0 Reference Manual：<https://dev.mysql.com/doc/refman/8.0/en/>
- Redis 官方文档：<https://redis.io/docs/latest/>
- HikariCP 连接池 sizing：<https://github.com/brettwooldridge/HikariCP/wiki/About-Pool-Sizing>
- Resilience4j 熔断器：<https://resilience4j.readme.io/docs>
- JDK Troubleshooting Guide：<https://docs.oracle.com/en/java/javase/17/troubleshooting/>

## 7. 免责声明

本目录内容仅用于技术演示与教学，不构成生产运维建议。文档中的命令可能具有破坏性，执行前必须在测试环境验证，并遵循变更管理与审批流程。
