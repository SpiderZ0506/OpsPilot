"""Deterministic synthetic replay scenarios for Harness experiments.

These scenarios are synthetic controls for environment/policy testing, not
production recordings. They are written in the same JSONL layout consumed by
``agent.tools.sources.replay.ReplayProvider`` and should be evaluated
separately from real recorded incidents.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from eval.schemas import IncidentCase

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval" / "harness" / "scenarios"
DEFAULT_DATASET = PROJECT_ROOT / "eval" / "datasets" / "synthetic_incidents.jsonl"


def _parse_iso(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


def _iso(value: datetime) -> str:
    return value.isoformat()


class ReplayWindowBuilder:
    """Small builder that writes a replay window compatible with ReplayProvider."""

    def __init__(
        self,
        incident_id: str,
        *,
        window_start: str,
        window_end: str,
        topology: dict[str, dict],
        timezone_name: str = "Asia/Shanghai",
        description: str = "",
    ) -> None:
        self.incident_id = incident_id
        self.window_start = _parse_iso(window_start)
        self.window_end = _parse_iso(window_end)
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        self.timezone_name = timezone_name
        self.description = description
        self.topology = {
            service: {
                "role": str(config.get("role") or ""),
                "upstream": list(config.get("upstream") or []),
                "downstream": list(config.get("downstream") or []),
                "middleware": list(config.get("middleware") or []),
            }
            for service, config in topology.items()
        }
        self.alerts: list[dict] = []
        self.metrics: list[dict] = []
        self.logs: list[dict] = []
        self.changes: list[dict] = []
        self.metric_units: dict[str, str] = {}

    def at(self, minutes_after_start: float) -> str:
        return _iso(self.window_start + timedelta(minutes=minutes_after_start))

    def before_end(self, minutes_before_end: float) -> str:
        return _iso(self.window_end - timedelta(minutes=minutes_before_end))

    def _series_times(self, count: int = 5) -> list[str]:
        if count < 2:
            return [_iso(self.window_start)]
        span = self.window_end - self.window_start
        return [
            _iso(self.window_start + span * index / (count - 1))
            for index in range(count)
        ]

    def add_alert(
        self,
        service: str,
        name: str,
        severity: str,
        description: str,
        *,
        starts_at: str | None = None,
        ends_at: str | None = None,
        status: str = "active",
        labels: dict | None = None,
    ) -> None:
        if service not in self.topology:
            raise ValueError(f"Unknown alert service: {service}")
        self.alerts.append(
            {
                "service": service,
                "name": name,
                "severity": severity,
                "description": description,
                "starts_at": starts_at or self.before_end(30),
                "ends_at": ends_at,
                "status": status,
                "labels": labels or {},
            }
        )

    def add_metric_series(
        self,
        service: str,
        metric: str,
        values: list[float],
        *,
        unit: str | None = None,
        timestamps: list[str] | None = None,
    ) -> None:
        if service not in self.topology:
            raise ValueError(f"Unknown metric service: {service}")
        if not values:
            raise ValueError("Metric series needs at least one value")
        times = timestamps or self._series_times(len(values))
        if len(times) != len(values):
            raise ValueError("timestamps length must match values length")
        if unit:
            self.metric_units[metric] = unit
        for timestamp, value in zip(times, values):
            self.metrics.append(
                {
                    "service": service,
                    "metric": metric,
                    "ts": timestamp,
                    "value": value,
                    "unit": unit,
                }
            )

    def add_log(
        self,
        service: str,
        template: str,
        *,
        count: int = 1,
        level: str = "ERROR",
        ts: str | None = None,
    ) -> None:
        if service not in self.topology:
            raise ValueError(f"Unknown log service: {service}")
        self.logs.append(
            {
                "service": service,
                "ts": ts or self.before_end(10),
                "level": level,
                "template": template,
                "count": int(count),
            }
        )

    def add_change(
        self,
        service: str,
        change_id: str,
        change_type: str,
        description: str,
        *,
        started_at: str | None = None,
        **extra,
    ) -> None:
        if service not in self.topology:
            raise ValueError(f"Unknown change service: {service}")
        row = {
            "service": service,
            "change_id": change_id,
            "type": change_type,
            "started_at": started_at or self.at(20),
            "description": description,
        }
        row.update(extra)
        self.changes.append(row)

    def write(self, output_root: str | Path) -> Path:
        target = Path(output_root) / self.incident_id
        target.mkdir(parents=True, exist_ok=True)
        services = sorted(self.topology)
        meta = {
            "schema_version": 1,
            "incident_id": self.incident_id,
            "recorded_at": _iso(self.window_end),
            "window_start": _iso(self.window_start),
            "window_end": _iso(self.window_end),
            "timezone": self.timezone_name,
            "services": services,
            "service_map": {service: service for service in services},
            "metric_units": dict(self.metric_units),
            "sources": {
                "scenario": "synthetic_harness",
                "description": self.description,
            },
            "counts": {
                "services": len(services),
                "metrics": len(self.metrics),
                "logs": len(self.logs),
                "changes": len(self.changes),
                "alerts": len(self.alerts),
            },
        }
        (target / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (target / "topology.json").write_text(
            json.dumps(self.topology, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self._write_jsonl(target / "alerts.jsonl", self.alerts)
        self._write_jsonl(target / "metrics.jsonl", self.metrics)
        self._write_jsonl(target / "logs.jsonl", self.logs)
        self._write_jsonl(target / "changes.jsonl", self.changes)
        return target

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict]) -> None:
        content = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        )
        path.write_text(content, encoding="utf-8")


@dataclass
class SyntheticScenario:
    builder: ReplayWindowBuilder
    cases: list[dict] = field(default_factory=list)


def _cache_stampede_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "cache-stampede-20261215",
        window_start="2026-12-15T09:00:00+08:00",
        window_end="2026-12-15T10:00:00+08:00",
        description="合成场景：缓存 TTL 配置变更触发缓存击穿与数据库回退",
        topology={
            "gateway-service": {
                "role": "API gateway",
                "downstream": ["catalog-service", "inventory-service"],
                "middleware": ["Envoy"],
            },
            "catalog-service": {
                "role": "product catalog orchestration",
                "upstream": ["gateway-service"],
                "downstream": ["cache-service"],
            },
            "cache-service": {
                "role": "shared cache",
                "upstream": ["catalog-service"],
                "middleware": ["Valkey"],
            },
            "inventory-service": {
                "role": "healthy control service",
                "upstream": ["gateway-service"],
                "middleware": ["PostgreSQL"],
            },
        },
    )
    builder.add_alert(
        "catalog-service",
        "CatalogHighLatency",
        "critical",
        "最近 2 分钟 catalog 的 P95 延迟为 1800ms，缓存命中率下降。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "cache-service",
        "CacheMissRateHigh",
        "warning",
        "最近 2 分钟 cache 的 miss rate 为 92%。",
        starts_at=builder.before_end(14),
    )
    builder.add_alert(
        "inventory-service",
        "InventoryQueueWarning",
        "warning",
        "inventory 异步任务积压 15 条，属于健康对照噪声。",
        starts_at=builder.before_end(25),
    )
    builder.add_metric_series(
        "catalog-service", "error_rate", [0.01, 0.02, 0.15, 0.22, 0.18], unit="%"
    )
    builder.add_metric_series(
        "catalog-service", "rt", [120, 150, 900, 1800, 1400], unit="ms"
    )
    builder.add_metric_series(
        "cache-service", "error_rate", [0.0, 0.0, 0.01, 0.02, 0.01], unit="%"
    )
    builder.add_metric_series(
        "cache-service", "rt", [5, 6, 7, 8, 7], unit="ms"
    )
    builder.add_metric_series(
        "cache-service", "cache_miss_rate", [0.1, 0.2, 0.75, 0.92, 0.88], unit="%"
    )
    builder.add_metric_series(
        "gateway-service", "error_rate", [0.005, 0.01, 0.08, 0.1, 0.07], unit="%"
    )
    builder.add_metric_series(
        "gateway-service", "rt", [80, 90, 300, 420, 380], unit="ms"
    )
    builder.add_metric_series(
        "inventory-service", "error_rate", [0.002, 0.002, 0.003, 0.002, 0.002], unit="%"
    )
    builder.add_metric_series(
        "inventory-service", "rt", [45, 44, 46, 45, 45], unit="ms"
    )
    builder.add_log(
        "catalog-service",
        "cache miss storm detected: 1200 misses/s, fallback to database",
        count=540,
        ts=builder.before_end(12),
    )
    builder.add_log(
        "cache-service",
        "eviction storm: TTL reduced to 5s by config change",
        count=210,
        ts=builder.before_end(12),
    )
    builder.add_log(
        "gateway-service",
        "upstream catalog-service returned 504",
        count=35,
        ts=builder.before_end(10),
    )
    builder.add_change(
        "cache-service",
        "CHG-CACHE-1101",
        "config",
        "将 cache TTL 从 300s 调整为 5s，触发缓存击穿。",
        started_at=builder.at(28),
        source="flagd",
    )
    builder.add_change(
        "inventory-service",
        "CHG-INV-500",
        "deployment",
        "库存服务例行发布，无异常。",
        started_at=builder.at(12),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-cache-001",
                "incident_id": builder.incident_id,
                "query": "分析 catalog-service 最近1小时的延迟升高，关联下游服务变更并定位根因。",
                "root_cause_service": "cache-service",
                "fault_type": "cache_stampede",
                "root_cause_keywords": ["cache-service", "缓存服务"],
                "fault_type_keywords": ["缓存击穿", "cache miss", "TTL"],
                "evidence_required": {
                    "metrics": ["rt", "error_rate"],
                    "alerts": ["CatalogHighLatency", "CacheMissRateHigh"],
                    "logs": ["cache miss storm", "eviction storm"],
                    "changes": ["CHG-CACHE-1101"],
                    "topology": ["gateway-service", "cache-service"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-catalog",
                        "category": "metrics",
                        "services": ["catalog-service"],
                        "keywords": ["rt", "error_rate"],
                    },
                    {
                        "id": "alerts-support",
                        "category": "alerts",
                        "services": ["catalog-service", "cache-service"],
                        "keywords": ["CatalogHighLatency", "CacheMissRateHigh"],
                    },
                    {
                        "id": "logs-catalog",
                        "category": "logs",
                        "services": ["catalog-service"],
                        "keywords": ["cache miss storm"],
                    },
                    {
                        "id": "logs-cache",
                        "category": "logs",
                        "services": ["cache-service"],
                        "keywords": ["eviction storm"],
                    },
                    {
                        "id": "changes-cache",
                        "category": "changes",
                        "services": ["cache-service"],
                        "keywords": ["CHG-CACHE-1101"],
                    },
                    {
                        "id": "topology-path",
                        "category": "topology",
                        "services": [],
                        "keywords_all": ["gateway-service", "cache-service"],
                    },
                ],
                "tags": ["synthetic", "cache", "multi_service"],
                "notes": "合成多服务场景：cache TTL 配置变更导致缓存击穿；inventory 为健康对照。",
            }
        ],
    )


def _ledger_lock_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "ledger-lock-20261215",
        window_start="2026-12-15T10:30:00+08:00",
        window_end="2026-12-15T11:30:00+08:00",
        description="合成场景：账本批量归档事务导致数据库锁等待",
        topology={
            "edge-gateway": {
                "role": "edge API gateway",
                "downstream": ["ledger-service", "notify-service"],
                "middleware": ["Envoy"],
            },
            "ledger-service": {
                "role": "ledger write service",
                "upstream": ["edge-gateway"],
                "downstream": ["audit-service"],
                "middleware": ["PostgreSQL"],
            },
            "notify-service": {
                "role": "notification service",
                "upstream": ["edge-gateway"],
                "middleware": ["Valkey"],
            },
            "audit-service": {
                "role": "healthy audit consumer",
                "upstream": ["ledger-service"],
            },
        },
    )
    builder.add_alert(
        "ledger-service",
        "LedgerLockWait",
        "critical",
        "最近 2 分钟 ledger 出现 18 条锁等待日志，写入延迟升高。",
        starts_at=builder.before_end(18),
    )
    builder.add_alert(
        "notify-service",
        "NotifyBacklogWarning",
        "warning",
        "notify 队列积压 120 条，属于健康服务噪声。",
        starts_at=builder.before_end(24),
    )
    builder.add_metric_series(
        "ledger-service", "error_rate", [0.0, 0.01, 0.08, 0.16, 0.12], unit="%"
    )
    builder.add_metric_series(
        "ledger-service", "rt", [60, 80, 600, 1300, 950], unit="ms"
    )
    builder.add_metric_series("ledger-service", "qps", [200, 205, 150, 90, 110])
    builder.add_metric_series(
        "edge-gateway", "error_rate", [0.002, 0.004, 0.05, 0.09, 0.06], unit="%"
    )
    builder.add_metric_series(
        "edge-gateway", "rt", [70, 75, 300, 520, 410], unit="ms"
    )
    builder.add_metric_series(
        "notify-service", "error_rate", [0.001, 0.001, 0.002, 0.001, 0.001], unit="%"
    )
    builder.add_metric_series(
        "notify-service", "rt", [30, 31, 32, 30, 31], unit="ms"
    )
    builder.add_metric_series(
        "audit-service", "error_rate", [0.0, 0.0, 0.0, 0.0, 0.0], unit="%"
    )
    builder.add_log(
        "edge-gateway",
        "upstream ledger-service timeout after 3000ms",
        count=48,
        ts=builder.before_end(12),
    )
    builder.add_log(
        "ledger-service",
        "lock wait timeout: relation ledger_entries awaits ACCESS EXCLUSIVE lock",
        count=320,
        ts=builder.before_end(12),
    )
    builder.add_change(
        "ledger-service",
        "CHG-LEDGER-2201",
        "config",
        "调整批量归档任务事务范围过大，导致表锁等待。",
        started_at=builder.at(25),
        source="flagd",
    )
    builder.add_change(
        "notify-service",
        "CHG-NOTIFY-77",
        "deployment",
        "通知模板例行更新，与故障无关。",
        started_at=builder.at(10),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-ledger-001",
                "incident_id": builder.incident_id,
                "query": "排查 edge-gateway 最近1小时的错误，定位根因服务并收集证据。",
                "root_cause_service": "ledger-service",
                "fault_type": "db_lock_contention",
                "root_cause_keywords": ["ledger-service", "账本服务"],
                "fault_type_keywords": ["锁等待", "lock wait", "ACCESS EXCLUSIVE"],
                "evidence_required": {
                    "metrics": ["rt", "error_rate"],
                    "alerts": ["LedgerLockWait"],
                    "logs": ["ledger-service timeout", "lock wait"],
                    "changes": ["CHG-LEDGER-2201"],
                    "topology": ["ledger-service", "notify-service"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-ledger",
                        "category": "metrics",
                        "services": ["ledger-service"],
                        "keywords": ["rt", "error_rate"],
                    },
                    {
                        "id": "alerts-ledger",
                        "category": "alerts",
                        "services": ["ledger-service"],
                        "keywords": ["LedgerLockWait"],
                    },
                    {
                        "id": "logs-gateway",
                        "category": "logs",
                        "services": ["edge-gateway"],
                        "keywords": ["ledger-service timeout"],
                    },
                    {
                        "id": "logs-ledger",
                        "category": "logs",
                        "services": ["ledger-service"],
                        "keywords": ["lock wait", "ACCESS EXCLUSIVE"],
                    },
                    {
                        "id": "changes-ledger",
                        "category": "changes",
                        "services": ["ledger-service"],
                        "keywords": ["CHG-LEDGER-2201"],
                    },
                    {
                        "id": "topology-path",
                        "category": "topology",
                        "services": [],
                        "keywords_all": ["ledger-service", "notify-service"],
                    },
                ],
                "tags": ["synthetic", "db_lock", "multi_service", "new_service_names"],
                "notes": "合成场景：新的服务命名集合（edge-gateway/ledger-service 等），检验策略不依赖固定服务名；notify 为干扰项。",
            }
        ],
    )


def _report_memory_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "report-memory-20261215",
        window_start="2026-12-15T14:00:00+08:00",
        window_end="2026-12-15T15:00:00+08:00",
        description="合成场景：报表服务内存泄漏 OOM，含空变更与干扰告警",
        topology={
            "gateway-service": {
                "role": "API gateway",
                "downstream": ["report-service", "payment-service", "inventory-service"],
                "middleware": ["Envoy"],
            },
            "report-service": {
                "role": "report renderer",
                "upstream": ["gateway-service"],
            },
            "payment-service": {
                "role": "healthy service with harmless warning",
                "upstream": ["gateway-service"],
                "middleware": ["Valkey"],
            },
            "inventory-service": {
                "role": "healthy control service",
                "upstream": ["gateway-service"],
                "middleware": ["PostgreSQL"],
            },
        },
    )
    builder.add_alert(
        "report-service",
        "ReportWorkerOOM",
        "critical",
        "最近 2 分钟 report 进程内存使用率 98%，发生 OOM 重启。",
        starts_at=builder.before_end(12),
    )
    builder.add_alert(
        "payment-service",
        "PaymentLatencyWarning",
        "warning",
        "payment 延迟轻微波动，属于正常噪声。",
        starts_at=builder.before_end(20),
    )
    builder.add_metric_series(
        "report-service", "memory_usage", [55, 62, 78, 92, 98], unit="%"
    )
    builder.add_metric_series(
        "report-service", "error_rate", [0.001, 0.01, 0.05, 0.12, 0.2], unit="%"
    )
    builder.add_metric_series(
        "gateway-service", "error_rate", [0.001, 0.001, 0.03, 0.06, 0.04], unit="%"
    )
    builder.add_metric_series(
        "payment-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_metric_series(
        "inventory-service", "error_rate", [0.002, 0.002, 0.002, 0.002, 0.002], unit="%"
    )
    builder.add_log(
        "report-service",
        "java.lang.OutOfMemoryError: Java heap space while rendering report",
        count=85,
        ts=builder.before_end(8),
    )
    builder.add_log(
        "gateway-service",
        "upstream report-service returned 502",
        count=10,
        ts=builder.before_end(8),
    )
    # 故意不写 changes：验证空数据返回与无变更证据场景。
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-report-001",
                "incident_id": builder.incident_id,
                "query": "分析 report-service 今天的异常原因并收集证据。",
                "root_cause_service": "report-service",
                "fault_type": "memory_leak",
                "root_cause_keywords": ["report-service", "报表服务"],
                "fault_type_keywords": ["OOM", "OutOfMemory", "内存泄漏"],
                "evidence_required": {
                    "metrics": ["memory_usage", "error_rate"],
                    "alerts": ["ReportWorkerOOM"],
                    "logs": ["OutOfMemoryError", "report-service returned 502"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-report",
                        "category": "metrics",
                        "services": ["report-service"],
                        "keywords": ["memory_usage", "error_rate"],
                    },
                    {
                        "id": "alerts-report",
                        "category": "alerts",
                        "services": ["report-service"],
                        "keywords": ["ReportWorkerOOM"],
                    },
                    {
                        "id": "logs-report",
                        "category": "logs",
                        "services": ["report-service"],
                        "keywords": ["OutOfMemoryError"],
                    },
                    {
                        "id": "logs-gateway",
                        "category": "logs",
                        "services": ["gateway-service"],
                        "keywords": ["report-service returned 502"],
                    },
                ],
                "tags": ["synthetic", "memory", "empty_changes", "time_today"],
                "notes": "合成场景：无 changes 数据、存在干扰告警；需先查 topology 再查 gateway 日志。",
            }
        ],
    )


def _search_index_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "search-index-20261215",
        window_start="2026-12-15T16:00:00+08:00",
        window_end="2026-12-15T17:00:00+08:00",
        description="合成场景：索引映射不兼容变更与回滚",
        topology={
            "web-gateway": {
                "role": "web API gateway",
                "downstream": ["search-service", "auth-service"],
                "middleware": ["Envoy"],
            },
            "search-service": {
                "role": "search orchestration",
                "upstream": ["web-gateway"],
                "downstream": ["index-service"],
            },
            "index-service": {
                "role": "search index backend",
                "upstream": ["search-service"],
                "middleware": ["Elasticsearch"],
            },
            "auth-service": {
                "role": "healthy control service",
                "upstream": ["web-gateway"],
            },
        },
    )
    builder.add_alert(
        "search-service",
        "SearchEmptyResultRateHigh",
        "critical",
        "最近 2 分钟 search 空结果占比 45%。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "index-service",
        "IndexMappingError",
        "critical",
        "index 写入映射冲突导致文档丢弃。",
        starts_at=builder.before_end(14),
    )
    builder.add_alert(
        "auth-service",
        "AuthTokenRefreshWarning",
        "warning",
        "auth token 刷新队列轻微抖动，健康对照。",
        starts_at=builder.before_end(22),
    )
    builder.add_metric_series(
        "search-service", "error_rate", [0.01, 0.02, 0.2, 0.32, 0.28], unit="%"
    )
    builder.add_metric_series(
        "search-service", "rt", [90, 100, 500, 700, 600], unit="ms"
    )
    builder.add_metric_series(
        "index-service", "error_rate", [0.0, 0.01, 0.15, 0.2, 0.18], unit="%"
    )
    builder.add_metric_series(
        "index-service", "rt", [40, 45, 200, 260, 230], unit="ms"
    )
    builder.add_metric_series(
        "web-gateway", "error_rate", [0.002, 0.003, 0.08, 0.1, 0.09], unit="%"
    )
    builder.add_metric_series(
        "web-gateway", "rt", [60, 65, 350, 420, 390], unit="ms"
    )
    builder.add_metric_series(
        "auth-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_metric_series(
        "auth-service", "rt", [25, 26, 27, 26, 25], unit="ms"
    )
    builder.add_log(
        "search-service",
        "index query returned mapping error: field category changed type",
        count=420,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "index-service",
        "mapping update rejected document: incompatible field type",
        count=180,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "web-gateway",
        "upstream search-service returned 500",
        count=22,
        ts=builder.before_end(8),
    )
    builder.add_change(
        "index-service",
        "CHG-IDX-4401",
        "deployment",
        "发布将 field category 从 keyword 改为 text，破坏索引映射兼容性。",
        started_at=builder.at(20),
    )
    builder.add_change(
        "search-service",
        "CHG-SRCH-4402",
        "config",
        "搜索侧查询仍按 keyword 精确匹配，未同步新映射。",
        started_at=builder.at(25),
    )
    builder.add_change(
        "index-service",
        "CHG-IDX-4403",
        "rollback",
        "回滚索引映射到兼容版本，空结果率恢复。",
        started_at=builder.at(42),
    )
    builder.add_change(
        "auth-service",
        "CHG-AUTH-900",
        "deployment",
        "认证服务例行发布，无异常。",
        started_at=builder.at(10),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-search-001",
                "incident_id": builder.incident_id,
                "query": "排查 search-service 最近1小时的结果异常，关联上下游变更并定位根因。",
                "root_cause_service": "index-service",
                "fault_type": "index_mapping_regression",
                "root_cause_keywords": ["index-service", "索引服务"],
                "fault_type_keywords": ["映射", "mapping", "不兼容"],
                "evidence_required": {
                    "metrics": ["error_rate", "rt"],
                    "alerts": ["SearchEmptyResultRateHigh", "IndexMappingError"],
                    "logs": ["incompatible field type"],
                    "changes": ["CHG-IDX-4401", "CHG-SRCH-4402", "CHG-IDX-4403"],
                    "topology": ["index-service"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-search",
                        "category": "metrics",
                        "services": ["search-service"],
                        "keywords": ["error_rate", "rt"],
                    },
                    {
                        "id": "alerts-support",
                        "category": "alerts",
                        "services": ["search-service", "index-service"],
                        "keywords": ["SearchEmptyResultRateHigh", "IndexMappingError"],
                    },
                    {
                        "id": "logs-index",
                        "category": "logs",
                        "services": ["index-service"],
                        "keywords": ["incompatible field type"],
                    },
                    {
                        "id": "changes-index-deploy",
                        "category": "changes",
                        "services": ["index-service"],
                        "keywords": ["CHG-IDX-4401"],
                    },
                    {
                        "id": "changes-search-config",
                        "category": "changes",
                        "services": ["search-service"],
                        "keywords": ["CHG-SRCH-4402"],
                    },
                    {
                        "id": "changes-index-rollback",
                        "category": "changes",
                        "services": ["index-service"],
                        "keywords": ["CHG-IDX-4403"],
                    },
                    {
                        "id": "topology-path",
                        "category": "topology",
                        "services": [],
                        "keywords": ["index-service"],
                    },
                ],
                "tags": ["synthetic", "contract", "multi_service", "new_service_names"],
                "notes": "合成多服务场景：索引映射不兼容变更和回滚；auth 为健康对照。",
            }
        ],
    )


def _auth_token_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "auth-token-20261215",
        window_start="2026-12-15T07:00:00+08:00",
        window_end="2026-12-15T08:00:00+08:00",
        description="合成场景：JWT 时钟偏移阈值发布导致认证失败",
        topology={
            "api-gateway": {
                "role": "API gateway",
                "downstream": ["session-service", "profile-service"],
                "middleware": ["Envoy"],
            },
            "session-service": {
                "role": "session orchestration",
                "upstream": ["api-gateway"],
                "downstream": ["auth-service"],
            },
            "auth-service": {
                "role": "token validation",
                "upstream": ["session-service"],
                "middleware": ["Valkey"],
            },
            "profile-service": {
                "role": "healthy control service",
                "upstream": ["api-gateway"],
                "middleware": ["PostgreSQL"],
            },
        },
    )
    builder.add_alert(
        "session-service",
        "SessionLoginFailureRateHigh",
        "critical",
        "最近 2 分钟 session 登录失败率 38%。",
        starts_at=builder.before_end(18),
    )
    builder.add_alert(
        "auth-service",
        "AuthTokenValidationFailure",
        "critical",
        "最近 2 分钟 auth token 校验失败 420 次，存在时钟偏移。",
        starts_at=builder.before_end(17),
    )
    builder.add_alert(
        "profile-service",
        "ProfileCacheWarning",
        "warning",
        "profile 缓存延迟轻微抖动，健康对照噪声。",
        starts_at=builder.before_end(25),
    )
    builder.add_metric_series(
        "session-service", "error_rate", [0.01, 0.02, 0.2, 0.38, 0.31], unit="%"
    )
    builder.add_metric_series(
        "session-service", "rt", [70, 80, 300, 450, 390], unit="ms"
    )
    builder.add_metric_series(
        "auth-service", "error_rate", [0.01, 0.01, 0.25, 0.42, 0.35], unit="%"
    )
    builder.add_metric_series(
        "auth-service", "rt", [25, 26, 90, 130, 110], unit="ms"
    )
    builder.add_metric_series(
        "api-gateway", "error_rate", [0.004, 0.005, 0.12, 0.2, 0.16], unit="%"
    )
    builder.add_metric_series(
        "profile-service", "error_rate", [0.001, 0.001, 0.002, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "session-service",
        "auth-service returned 401: token validation failed",
        count=180,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "auth-service",
        "token validation failed: clock skew 7s exceeds allowed 5s",
        count=420,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "api-gateway",
        "upstream session-service returned 401",
        count=25,
        ts=builder.before_end(9),
    )
    builder.add_change(
        "auth-service",
        "CHG-AUTH-5501",
        "deployment",
        "调整 JWT 时钟偏移阈值从 60s 调整为 5s，导致合法 token 被拒绝。",
        started_at=builder.at(22),
    )
    builder.add_change(
        "profile-service",
        "CHG-PROF-12",
        "deployment",
        "资料服务例行发布，无异常。",
        started_at=builder.at(35),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-auth-001",
                "incident_id": builder.incident_id,
                "query": "分析 session-service 最近1小时的登录失败原因，收集证据并定位根因。",
                "root_cause_service": "auth-service",
                "fault_type": "token_validation_regression",
                "root_cause_keywords": ["auth-service", "认证服务"],
                "fault_type_keywords": ["时钟偏移", "clock skew", "token 校验"],
                "evidence_required": {
                    "metrics": ["error_rate", "rt"],
                    "alerts": ["AuthTokenValidationFailure", "SessionLoginFailureRateHigh"],
                    "logs": ["auth-service returned 401", "clock skew"],
                    "changes": ["CHG-AUTH-5501"],
                    "topology": ["api-gateway", "auth-service"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-auth",
                        "category": "metrics",
                        "services": ["auth-service"],
                        "keywords": ["error_rate", "rt"],
                    },
                    {
                        "id": "alerts-auth",
                        "category": "alerts",
                        "services": ["auth-service", "session-service"],
                        "keywords": [
                            "AuthTokenValidationFailure",
                            "SessionLoginFailureRateHigh",
                        ],
                    },
                    {
                        "id": "logs-session",
                        "category": "logs",
                        "services": ["session-service"],
                        "keywords": ["auth-service returned 401"],
                    },
                    {
                        "id": "logs-auth",
                        "category": "logs",
                        "services": ["auth-service"],
                        "keywords": ["clock skew"],
                    },
                    {
                        "id": "changes-auth",
                        "category": "changes",
                        "services": ["auth-service"],
                        "keywords": ["CHG-AUTH-5501"],
                    },
                    {
                        "id": "topology-path",
                        "category": "topology",
                        "services": [],
                        "keywords_all": ["api-gateway", "auth-service"],
                    },
                ],
                "tags": ["synthetic", "auth", "multi_service", "new_service_names"],
                "notes": "合成场景：JWT 时钟偏移阈值变更导致登录失败；profile 为健康对照。",
            }
        ],
    )


def _billing_timeout_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "billing-timeout-20261215",
        window_start="2026-12-15T12:00:00+08:00",
        window_end="2026-12-15T13:00:00+08:00",
        description="合成场景：账单服务依赖税务服务超时，空变更数据",
        topology={
            "checkout-service": {
                "role": "checkout orchestration",
                "downstream": ["billing-service", "notification-service"],
                "middleware": ["Envoy"],
            },
            "billing-service": {
                "role": "billing service",
                "upstream": ["checkout-service"],
                "downstream": ["tax-service"],
            },
            "tax-service": {
                "role": "tax dependency",
                "upstream": ["billing-service"],
                "middleware": ["PostgreSQL"],
            },
            "notification-service": {
                "role": "healthy control service",
                "upstream": ["checkout-service"],
                "middleware": ["Valkey"],
            },
        },
    )
    builder.add_alert(
        "billing-service",
        "BillingProviderTimeout",
        "critical",
        "最近 2 分钟 billing 调用 tax 超时 240 次。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "checkout-service",
        "CheckoutPaymentFailureRateHigh",
        "critical",
        "最近 2 分钟 checkout 支付失败率 42%。",
        starts_at=builder.before_end(14),
    )
    builder.add_alert(
        "notification-service",
        "NotificationRetryWarning",
        "warning",
        "通知重试队列积压，健康对照噪声。",
        starts_at=builder.before_end(22),
    )
    builder.add_metric_series(
        "checkout-service", "error_rate", [0.005, 0.01, 0.2, 0.42, 0.35], unit="%"
    )
    builder.add_metric_series(
        "checkout-service", "rt", [90, 100, 500, 900, 780], unit="ms"
    )
    builder.add_metric_series(
        "billing-service", "error_rate", [0.01, 0.02, 0.25, 0.4, 0.34], unit="%"
    )
    builder.add_metric_series(
        "billing-service", "rt", [120, 140, 800, 1400, 1100], unit="ms"
    )
    builder.add_metric_series(
        "tax-service", "error_rate", [0.001, 0.001, 0.002, 0.002, 0.001], unit="%"
    )
    builder.add_metric_series(
        "notification-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "checkout-service",
        "billing-service returned 504 gateway timeout",
        count=120,
        ts=builder.before_end(9),
    )
    builder.add_log(
        "billing-service",
        "upstream tax-service timeout after 5000ms",
        count=240,
        ts=builder.before_end(9),
    )
    # 故意不写 changes：无变更数据场景。
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-billing-001",
                "incident_id": builder.incident_id,
                "query": "分析 checkout-service 最近1小时的支付失败告警，定位根因。",
                "root_cause_service": "billing-service",
                "fault_type": "dependency_timeout",
                "root_cause_keywords": ["billing-service", "账单服务"],
                "fault_type_keywords": ["超时", "timeout", "504"],
                "evidence_required": {
                    "metrics": ["error_rate", "rt"],
                    "alerts": ["BillingProviderTimeout", "CheckoutPaymentFailureRateHigh"],
                    "logs": ["billing-service returned 504", "tax-service timeout"],
                    "topology": ["billing-service", "notification-service"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-billing",
                        "category": "metrics",
                        "services": ["billing-service"],
                        "keywords": ["error_rate", "rt"],
                    },
                    {
                        "id": "alerts-billing",
                        "category": "alerts",
                        "services": ["billing-service", "checkout-service"],
                        "keywords": [
                            "BillingProviderTimeout",
                            "CheckoutPaymentFailureRateHigh",
                        ],
                    },
                    {
                        "id": "logs-checkout",
                        "category": "logs",
                        "services": ["checkout-service"],
                        "keywords": ["billing-service returned 504"],
                    },
                    {
                        "id": "logs-billing",
                        "category": "logs",
                        "services": ["billing-service"],
                        "keywords": ["tax-service timeout"],
                    },
                    {
                        "id": "topology-path",
                        "category": "topology",
                        "services": [],
                        "keywords_all": ["billing-service", "notification-service"],
                    },
                ],
                "tags": ["synthetic", "dependency_timeout", "multi_service", "empty_changes"],
                "notes": "合成场景：依赖超时；无 changes 数据、存在干扰告警、notification 为健康对照。",
            }
        ],
    )


def _stock_pool_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "stock-pool-20261215",
        window_start="2026-12-15T12:45:00+08:00",
        window_end="2026-12-15T13:45:00+08:00",
        description="合成场景：连接池配置变更导致库存服务连接耗尽",
        topology={
            "storefront-gateway": {
                "role": "storefront gateway",
                "downstream": ["catalog-api", "search-service"],
                "middleware": ["Envoy"],
            },
            "catalog-api": {
                "role": "catalog API",
                "upstream": ["storefront-gateway"],
                "downstream": ["stock-service"],
            },
            "stock-service": {
                "role": "stock service",
                "upstream": ["catalog-api"],
                "middleware": ["PostgreSQL"],
            },
            "search-service": {
                "role": "healthy control service",
                "upstream": ["storefront-gateway"],
            },
        },
    )
    builder.add_alert(
        "stock-service",
        "DbConnectionPoolExhausted",
        "critical",
        "最近 2 分钟 stock 连接池等待队列 50。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "catalog-api",
        "CatalogHighErrorRate",
        "critical",
        "最近 2 分钟 catalog 错误率 18%。",
        starts_at=builder.before_end(14),
    )
    builder.add_alert(
        "search-service",
        "SearchReindexNotice",
        "warning",
        "搜索索引例行重建，无异常。",
        starts_at=builder.before_end(30),
    )
    builder.add_metric_series(
        "catalog-api", "error_rate", [0.005, 0.01, 0.1, 0.18, 0.15], unit="%"
    )
    builder.add_metric_series(
        "catalog-api", "rt", [80, 90, 500, 800, 700], unit="ms"
    )
    builder.add_metric_series(
        "stock-service", "error_rate", [0.001, 0.01, 0.12, 0.24, 0.2], unit="%"
    )
    builder.add_metric_series(
        "stock-service", "rt", [40, 50, 400, 900, 750], unit="ms"
    )
    builder.add_metric_series(
        "stock-service", "qps", [180, 175, 90, 40, 55]
    )
    builder.add_metric_series(
        "storefront-gateway", "error_rate", [0.002, 0.004, 0.06, 0.1, 0.08], unit="%"
    )
    builder.add_metric_series(
        "search-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "catalog-api",
        "stock-service connection pool exhausted",
        count=90,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "stock-service",
        "pool exhausted: active=50 max=50 wait_ms=3200",
        count=260,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "storefront-gateway",
        "upstream catalog-api returned 503",
        count=20,
        ts=builder.before_end(8),
    )
    builder.add_change(
        "stock-service",
        "CHG-STOCK-6601",
        "config",
        "将连接池上限从 200 降为 50，引发连接池耗尽。",
        started_at=builder.at(18),
        source="flagd",
    )
    builder.add_change(
        "search-service",
        "CHG-SRCH-22",
        "deployment",
        "搜索服务例行发布，无异常。",
        started_at=builder.at(36),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-stock-001",
                "incident_id": builder.incident_id,
                "query": "分析 catalog-api 最近1小时的超时异常，关联上下游服务并定位根因。",
                "root_cause_service": "stock-service",
                "fault_type": "connection_pool_exhaustion",
                "root_cause_keywords": ["stock-service", "库存服务"],
                "fault_type_keywords": ["连接池", "connection pool", "耗尽"],
                "evidence_required": {
                    "metrics": ["error_rate", "rt"],
                    "alerts": ["DbConnectionPoolExhausted", "CatalogHighErrorRate"],
                    "logs": ["connection pool exhausted"],
                    "changes": ["CHG-STOCK-6601"],
                    "topology": ["stock-service"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-stock",
                        "category": "metrics",
                        "services": ["stock-service"],
                        "keywords": ["error_rate", "rt"],
                    },
                    {
                        "id": "alerts-stock",
                        "category": "alerts",
                        "services": ["stock-service", "catalog-api"],
                        "keywords": [
                            "DbConnectionPoolExhausted",
                            "CatalogHighErrorRate",
                        ],
                    },
                    {
                        "id": "logs-catalog",
                        "category": "logs",
                        "services": ["catalog-api"],
                        "keywords": ["stock-service connection pool exhausted"],
                    },
                    {
                        "id": "logs-stock",
                        "category": "logs",
                        "services": ["stock-service"],
                        "keywords": ["pool exhausted"],
                    },
                    {
                        "id": "changes-stock",
                        "category": "changes",
                        "services": ["stock-service"],
                        "keywords": ["CHG-STOCK-6601"],
                    },
                    {
                        "id": "topology-path",
                        "category": "topology",
                        "services": [],
                        "keywords": ["stock-service"],
                    },
                ],
                "tags": ["synthetic", "db_pool", "multi_service", "new_service_names"],
                "notes": "合成场景：连接池配置变更；搜索服务为健康对照。",
            }
        ],
    )


def _recommend_schema_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "recommend-schema-20261215",
        window_start="2026-12-15T17:20:00+08:00",
        window_end="2026-12-15T18:20:00+08:00",
        description="合成场景：推荐特征表 schema 变更导致降级",
        topology={
            "web-gateway": {
                "role": "web gateway",
                "downstream": ["recommend-service", "ads-service"],
                "middleware": ["Envoy"],
            },
            "recommend-service": {
                "role": "recommendation service",
                "upstream": ["web-gateway"],
                "downstream": ["feature-store"],
            },
            "feature-store": {
                "role": "feature storage",
                "upstream": ["recommend-service"],
                "middleware": ["Valkey"],
            },
            "ads-service": {
                "role": "healthy control service",
                "upstream": ["web-gateway"],
            },
        },
    )
    builder.add_alert(
        "recommend-service",
        "RecommendFallbackRateHigh",
        "critical",
        "最近 2 分钟 recommend 降级占比 35%。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "feature-store",
        "FeatureSchemaValidationFailed",
        "critical",
        "feature-store 特征 schema 校验失败 120 次。",
        starts_at=builder.before_end(14),
    )
    builder.add_alert(
        "ads-service",
        "AdsLatencyWarning",
        "warning",
        "ads 延迟轻微波动，健康对照。",
        starts_at=builder.before_end(25),
    )
    builder.add_metric_series(
        "recommend-service", "error_rate", [0.005, 0.01, 0.18, 0.35, 0.28], unit="%"
    )
    builder.add_metric_series(
        "recommend-service", "rt", [70, 80, 400, 650, 560], unit="ms"
    )
    builder.add_metric_series(
        "feature-store", "error_rate", [0.0, 0.002, 0.08, 0.15, 0.12], unit="%"
    )
    builder.add_metric_series(
        "feature-store", "rt", [25, 27, 90, 140, 120], unit="ms"
    )
    builder.add_metric_series(
        "web-gateway", "error_rate", [0.002, 0.003, 0.08, 0.14, 0.11], unit="%"
    )
    builder.add_metric_series(
        "ads-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "recommend-service",
        "feature-store schema mismatch for feature user_affinity",
        count=150,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "feature-store",
        "missing column user_affinity in feature view",
        count=120,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "web-gateway",
        "upstream recommend-service returned 500",
        count=18,
        ts=builder.before_end(9),
    )
    builder.add_change(
        "feature-store",
        "CHG-FEAT-7701",
        "deployment",
        "发布删除特征列 user_affinity，导致 schema 不兼容。",
        started_at=builder.at(18),
    )
    builder.add_change(
        "recommend-service",
        "CHG-REC-7702",
        "config",
        "推荐侧仍读取旧特征列 user_affinity，未同步新 schema。",
        started_at=builder.at(22),
    )
    builder.add_change(
        "ads-service",
        "CHG-ADS-9",
        "deployment",
        "广告服务例行发布，无异常。",
        started_at=builder.at(32),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-recommend-001",
                "incident_id": builder.incident_id,
                "query": "排查 recommend-service 最近1小时推荐降级的原因，定位根因并收集证据。",
                "root_cause_service": "feature-store",
                "fault_type": "feature_schema_mismatch",
                "root_cause_keywords": ["feature-store", "特征服务"],
                "fault_type_keywords": ["schema", "特征列", "missing column"],
                "evidence_required": {
                    "metrics": ["error_rate", "rt"],
                    "alerts": ["RecommendFallbackRateHigh", "FeatureSchemaValidationFailed"],
                    "logs": ["missing column"],
                    "changes": ["CHG-FEAT-7701", "CHG-REC-7702"],
                    "topology": ["feature-store"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-recommend",
                        "category": "metrics",
                        "services": ["recommend-service"],
                        "keywords": ["error_rate", "rt"],
                    },
                    {
                        "id": "alerts-recommend",
                        "category": "alerts",
                        "services": ["recommend-service", "feature-store"],
                        "keywords": [
                            "RecommendFallbackRateHigh",
                            "FeatureSchemaValidationFailed",
                        ],
                    },
                    {
                        "id": "logs-feature",
                        "category": "logs",
                        "services": ["feature-store"],
                        "keywords": ["missing column"],
                    },
                    {
                        "id": "changes-feature",
                        "category": "changes",
                        "services": ["feature-store"],
                        "keywords": ["CHG-FEAT-7701"],
                    },
                    {
                        "id": "changes-recommend",
                        "category": "changes",
                        "services": ["recommend-service"],
                        "keywords": ["CHG-REC-7702"],
                    },
                    {
                        "id": "topology-path",
                        "category": "topology",
                        "services": [],
                        "keywords": ["feature-store"],
                    },
                ],
                "tags": ["synthetic", "schema", "multi_service", "new_service_names"],
                "notes": "合成场景：特征表 schema 变更 + 推荐侧配置未同步；ads 为健康对照。",
            }
        ],
    )


def _analytics_disk_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "analytics-disk-20261215",
        window_start="2026-12-15T18:30:00+08:00",
        window_end="2026-12-15T19:30:00+08:00",
        description="合成场景：五服务拓扑下存储磁盘 IO 饱和",
        topology={
            "ingest-gateway": {
                "role": "ingest gateway",
                "downstream": ["transform-service", "query-service"],
                "middleware": ["Envoy"],
            },
            "transform-service": {
                "role": "transform worker",
                "upstream": ["ingest-gateway"],
                "downstream": ["storage-service"],
            },
            "storage-service": {
                "role": "analytics storage",
                "upstream": ["transform-service"],
                "middleware": ["PostgreSQL"],
            },
            "query-service": {
                "role": "query service",
                "upstream": ["ingest-gateway"],
                "downstream": ["metrics-service"],
            },
            "metrics-service": {
                "role": "healthy control service",
                "upstream": ["query-service"],
            },
        },
    )
    builder.add_alert(
        "storage-service",
        "StorageIoLatencyHigh",
        "critical",
        "最近 2 分钟 storage 磁盘 IO 等待 95%。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "transform-service",
        "TransformLatencyHigh",
        "critical",
        "最近 2 分钟 transform P95 延迟 2.4s。",
        starts_at=builder.before_end(14),
    )
    builder.add_alert(
        "metrics-service",
        "MetricsRollupWarning",
        "warning",
        "指标聚合任务轻微延迟，健康对照。",
        starts_at=builder.before_end(24),
    )
    builder.add_metric_series(
        "transform-service", "error_rate", [0.005, 0.01, 0.12, 0.2, 0.17], unit="%"
    )
    builder.add_metric_series(
        "transform-service", "rt", [110, 130, 900, 1800, 1500], unit="ms"
    )
    builder.add_metric_series(
        "storage-service", "error_rate", [0.001, 0.01, 0.1, 0.2, 0.16], unit="%"
    )
    builder.add_metric_series(
        "storage-service", "rt", [35, 45, 500, 1100, 900], unit="ms"
    )
    builder.add_metric_series(
        "ingest-gateway", "error_rate", [0.002, 0.004, 0.07, 0.12, 0.1], unit="%"
    )
    builder.add_metric_series(
        "ingest-gateway", "rt", [70, 80, 400, 600, 520], unit="ms"
    )
    builder.add_metric_series(
        "query-service", "error_rate", [0.001, 0.001, 0.002, 0.001, 0.001], unit="%"
    )
    builder.add_metric_series(
        "metrics-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "transform-service",
        "storage-service io timeout after 4000ms",
        count=110,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "storage-service",
        "disk io saturation: iowait 92% on volume /data",
        count=300,
        ts=builder.before_end(10),
    )
    builder.add_log(
        "ingest-gateway",
        "upstream transform-service returned 504",
        count=30,
        ts=builder.before_end(8),
    )
    builder.add_change(
        "storage-service",
        "CHG-STOR-8801",
        "config",
        "将磁盘 IO 限速阈值调低并启用同步刷盘，导致 IO 饱和。",
        started_at=builder.at(16),
    )
    builder.add_change(
        "metrics-service",
        "CHG-MET-5",
        "deployment",
        "指标服务例行发布，无异常。",
        started_at=builder.at(35),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-analytics-001",
                "incident_id": builder.incident_id,
                "query": "分析 transform-service 最近1小时的处理延迟异常，定位根因并收集证据。",
                "root_cause_service": "storage-service",
                "fault_type": "disk_io_saturation",
                "root_cause_keywords": ["storage-service", "存储服务"],
                "fault_type_keywords": ["IO", "iowait", "磁盘"],
                "evidence_required": {
                    "metrics": ["error_rate", "rt"],
                    "alerts": ["StorageIoLatencyHigh", "TransformLatencyHigh"],
                    "logs": ["io timeout", "disk io saturation"],
                    "changes": ["CHG-STOR-8801"],
                    "topology": ["ingest-gateway", "storage-service"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-storage",
                        "category": "metrics",
                        "services": ["storage-service"],
                        "keywords": ["error_rate", "rt"],
                    },
                    {
                        "id": "alerts-storage",
                        "category": "alerts",
                        "services": ["storage-service", "transform-service"],
                        "keywords": ["StorageIoLatencyHigh", "TransformLatencyHigh"],
                    },
                    {
                        "id": "logs-transform",
                        "category": "logs",
                        "services": ["transform-service"],
                        "keywords": ["storage-service io timeout"],
                    },
                    {
                        "id": "logs-storage",
                        "category": "logs",
                        "services": ["storage-service"],
                        "keywords": ["disk io saturation"],
                    },
                    {
                        "id": "changes-storage",
                        "category": "changes",
                        "services": ["storage-service"],
                        "keywords": ["CHG-STOR-8801"],
                    },
                    {
                        "id": "topology-path",
                        "category": "topology",
                        "services": [],
                        "keywords_all": ["ingest-gateway", "storage-service"],
                    },
                ],
                "tags": ["synthetic", "disk_io", "multi_service", "five_services"],
                "notes": "合成场景：5 服务拓扑，起始 transform-service，仅发现部分服务；query/metrics 为健康对照。",
            }
        ],
    )


def _checkout_cpu_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "checkout-cpu-20261215",
        window_start="2026-12-15T20:00:00+08:00",
        window_end="2026-12-15T21:00:00+08:00",
        description="合成场景：单服务 CPU 限流",
        topology={
            "edge-gateway": {
                "role": "edge gateway",
                "downstream": ["checkout-service", "inventory-service", "payment-service"],
                "middleware": ["Envoy"],
            },
            "checkout-service": {
                "role": "checkout service",
                "upstream": ["edge-gateway"],
                "middleware": ["Valkey"],
            },
            "inventory-service": {
                "role": "healthy control service",
                "upstream": ["edge-gateway"],
                "middleware": ["PostgreSQL"],
            },
            "payment-service": {
                "role": "healthy control service",
                "upstream": ["edge-gateway"],
                "middleware": ["Valkey"],
            },
        },
    )
    builder.add_alert(
        "checkout-service",
        "CheckoutCpuThrottling",
        "critical",
        "最近 2 分钟 checkout CPU 限流比例 68%。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "inventory-service",
        "InventoryWarmupNotice",
        "warning",
        "库存缓存预热任务运行中，属于健康对照噪声。",
        starts_at=builder.before_end(24),
    )
    builder.add_metric_series(
        "checkout-service", "cpu_usage", [40, 55, 88, 96, 90], unit="%"
    )
    builder.add_metric_series(
        "checkout-service", "error_rate", [0.01, 0.02, 0.1, 0.18, 0.15], unit="%"
    )
    builder.add_metric_series(
        "inventory-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_metric_series(
        "payment-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "checkout-service",
        "cpu throttling detected: cgroup quota exceeded",
        count=120,
        ts=builder.before_end(10),
    )
    builder.add_change(
        "checkout-service",
        "CHG-CHK-9901",
        "config",
        "将 checkout CPU limit 从 4 核降为 1 核，触发限流。",
        started_at=builder.at(20),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-checkout-cpu-001",
                "incident_id": builder.incident_id,
                "query": "分析 checkout-service 最近1小时的超时，给出根因和证据。",
                "root_cause_service": "checkout-service",
                "fault_type": "cpu_throttling",
                "root_cause_keywords": ["checkout-service", "结算服务"],
                "fault_type_keywords": ["CPU", "限流", "throttling"],
                "evidence_required": {
                    "metrics": ["cpu_usage", "error_rate"],
                    "alerts": ["CheckoutCpuThrottling"],
                    "logs": ["cpu throttling"],
                    "changes": ["CHG-CHK-9901"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-checkout",
                        "category": "metrics",
                        "services": ["checkout-service"],
                        "keywords": ["cpu_usage", "error_rate"],
                    },
                    {
                        "id": "alerts-checkout",
                        "category": "alerts",
                        "services": ["checkout-service"],
                        "keywords": ["CheckoutCpuThrottling"],
                    },
                    {
                        "id": "logs-checkout",
                        "category": "logs",
                        "services": ["checkout-service"],
                        "keywords": ["cpu throttling"],
                    },
                    {
                        "id": "changes-checkout",
                        "category": "changes",
                        "services": ["checkout-service"],
                        "keywords": ["CHG-CHK-9901"],
                    },
                ],
                "tags": ["synthetic", "cpu", "single_service"],
                "notes": "合成单服务场景：起始服务即可取全证据，不需要 topology。",
            }
        ],
    )


def _profile_cache_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "profile-cache-20261215",
        window_start="2026-12-15T21:00:00+08:00",
        window_end="2026-12-15T22:00:00+08:00",
        description="合成场景：单服务热点 key 缓存抖动，空变更数据",
        topology={
            "api-gateway": {
                "role": "API gateway",
                "downstream": ["profile-service", "auth-service"],
                "middleware": ["Envoy"],
            },
            "profile-service": {
                "role": "profile service",
                "upstream": ["api-gateway"],
            },
            "auth-service": {
                "role": "healthy control service",
                "upstream": ["api-gateway"],
            },
        },
    )
    builder.add_alert(
        "profile-service",
        "ProfileCacheLatencyHigh",
        "critical",
        "最近 2 分钟 profile 缓存 P95 延迟 450ms。",
        starts_at=builder.before_end(14),
    )
    builder.add_alert(
        "auth-service",
        "AuthJwtRotationNotice",
        "warning",
        "认证密钥例行轮换，属于健康对照噪声。",
        starts_at=builder.before_end(22),
    )
    builder.add_metric_series(
        "profile-service", "rt", [20, 30, 200, 450, 400], unit="ms"
    )
    builder.add_metric_series(
        "profile-service", "error_rate", [0.0, 0.01, 0.03, 0.05, 0.04], unit="%"
    )
    builder.add_metric_series(
        "auth-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "profile-service",
        "hot key contention on profile:{user_id}, cache latency spike",
        count=230,
        ts=builder.before_end(10),
    )
    # 故意不写 changes：无变更数据场景。
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-profile-cache-001",
                "incident_id": builder.incident_id,
                "query": "profile-service 最近1小时的延迟异常原因是什么？",
                "root_cause_service": "profile-service",
                "fault_type": "cache_key_contention",
                "root_cause_keywords": ["profile-service", "资料服务"],
                "fault_type_keywords": ["热点 key", "hot key", "缓存"],
                "evidence_required": {
                    "metrics": ["rt", "error_rate"],
                    "alerts": ["ProfileCacheLatencyHigh"],
                    "logs": ["hot key contention"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-profile",
                        "category": "metrics",
                        "services": ["profile-service"],
                        "keywords": ["rt", "error_rate"],
                    },
                    {
                        "id": "alerts-profile",
                        "category": "alerts",
                        "services": ["profile-service"],
                        "keywords": ["ProfileCacheLatencyHigh"],
                    },
                    {
                        "id": "logs-profile",
                        "category": "logs",
                        "services": ["profile-service"],
                        "keywords": ["hot key contention"],
                    },
                ],
                "tags": ["synthetic", "cache", "single_service", "empty_changes"],
                "notes": "合成单服务场景：空 changes、干扰告警；不需要 topology。",
            }
        ],
    )


def _tax_deadline_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "tax-deadline-20261215",
        window_start="2026-12-15T22:00:00+08:00",
        window_end="2026-12-15T23:00:00+08:00",
        description="合成场景：单服务超时阈值发布导致 SLA 违约",
        topology={
            "checkout-service": {
                "role": "checkout service",
                "downstream": ["tax-service", "notification-service"],
                "middleware": ["Envoy"],
            },
            "tax-service": {
                "role": "tax service",
                "upstream": ["checkout-service"],
            },
            "notification-service": {
                "role": "healthy control service",
                "upstream": ["checkout-service"],
            },
        },
    )
    builder.add_alert(
        "tax-service",
        "TaxDeadlineExceeded",
        "critical",
        "最近 2 分钟 tax 任务超过 SLA 500 次。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "notification-service",
        "NotificationDigestDelay",
        "warning",
        "通知摘要任务略延迟，属于健康对照噪声。",
        starts_at=builder.before_end(24),
    )
    builder.add_metric_series(
        "tax-service", "rt", [60, 80, 600, 1400, 1100], unit="ms"
    )
    builder.add_metric_series(
        "tax-service", "error_rate", [0.001, 0.01, 0.1, 0.22, 0.18], unit="%"
    )
    builder.add_metric_series(
        "notification-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "tax-service",
        "deadline exceeded while calling external tax table service",
        count=180,
        ts=builder.before_end(10),
    )
    builder.add_change(
        "tax-service",
        "CHG-TAX-1201",
        "config",
        "外部税表适配超时阈值从 2000ms 调低到 300ms。",
        started_at=builder.at(15),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-tax-001",
                "incident_id": builder.incident_id,
                "query": "分析 tax-service 最近1小时的处理超时，定位根因并收集证据。",
                "root_cause_service": "tax-service",
                "fault_type": "dependency_deadline_exceeded",
                "root_cause_keywords": ["tax-service", "税务服务"],
                "fault_type_keywords": ["deadline", "超时", "SLA"],
                "evidence_required": {
                    "metrics": ["rt", "error_rate"],
                    "alerts": ["TaxDeadlineExceeded"],
                    "logs": ["deadline exceeded"],
                    "changes": ["CHG-TAX-1201"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-tax",
                        "category": "metrics",
                        "services": ["tax-service"],
                        "keywords": ["rt", "error_rate"],
                    },
                    {
                        "id": "alerts-tax",
                        "category": "alerts",
                        "services": ["tax-service"],
                        "keywords": ["TaxDeadlineExceeded"],
                    },
                    {
                        "id": "logs-tax",
                        "category": "logs",
                        "services": ["tax-service"],
                        "keywords": ["deadline exceeded"],
                    },
                    {
                        "id": "changes-tax",
                        "category": "changes",
                        "services": ["tax-service"],
                        "keywords": ["CHG-TAX-1201"],
                    },
                ],
                "tags": ["synthetic", "timeout", "single_service"],
                "notes": "合成单服务场景：四个证据单元都在起始服务。",
            }
        ],
    )


def _notification_rate_scenario() -> SyntheticScenario:
    builder = ReplayWindowBuilder(
        "notification-rate-20261215",
        window_start="2026-12-15T23:00:00+08:00",
        window_end="2026-12-16T00:00:00+08:00",
        description="合成场景：单服务速率限制误配",
        topology={
            "event-bus": {
                "role": "event bus",
                "downstream": ["notify-service", "audit-service"],
                "middleware": ["Envoy"],
            },
            "notify-service": {
                "role": "notification sender",
                "upstream": ["event-bus"],
            },
            "audit-service": {
                "role": "healthy control service",
                "upstream": ["event-bus"],
                "middleware": ["PostgreSQL"],
            },
        },
    )
    builder.add_alert(
        "notify-service",
        "NotifySendFailureRateHigh",
        "critical",
        "最近 2 分钟 notify 发送失败率 60%。",
        starts_at=builder.before_end(15),
    )
    builder.add_alert(
        "audit-service",
        "AuditBatchNotice",
        "warning",
        "审计批量落盘任务运行中，属于健康对照噪声。",
        starts_at=builder.before_end(25),
    )
    builder.add_metric_series(
        "notify-service", "error_rate", [0.005, 0.02, 0.3, 0.6, 0.5], unit="%"
    )
    builder.add_metric_series(
        "notify-service", "rt", [30, 35, 120, 250, 210], unit="ms"
    )
    builder.add_metric_series(
        "audit-service", "error_rate", [0.001, 0.001, 0.001, 0.001, 0.001], unit="%"
    )
    builder.add_log(
        "notify-service",
        "rate limiter rejected 60% of outbound messages: limit=10/s",
        count=400,
        ts=builder.before_end(10),
    )
    builder.add_change(
        "notify-service",
        "CHG-NOTIFY-1301",
        "config",
        "将出站速率限制从 1000/s 误配为 10/s。",
        started_at=builder.at(20),
    )
    return SyntheticScenario(
        builder=builder,
        cases=[
            {
                "id": "syn-notify-001",
                "incident_id": builder.incident_id,
                "query": "排查 notify-service 最近1小时的发送失败原因，收集证据并定位根因。",
                "root_cause_service": "notify-service",
                "fault_type": "rate_limit_misconfig",
                "root_cause_keywords": ["notify-service", "通知服务"],
                "fault_type_keywords": ["rate limiter", "限流", "速率限制"],
                "evidence_required": {
                    "metrics": ["error_rate", "rt"],
                    "alerts": ["NotifySendFailureRateHigh"],
                    "logs": ["rate limiter rejected"],
                    "changes": ["CHG-NOTIFY-1301"],
                },
                "evidence_spec": [
                    {
                        "id": "metrics-notify",
                        "category": "metrics",
                        "services": ["notify-service"],
                        "keywords": ["error_rate", "rt"],
                    },
                    {
                        "id": "alerts-notify",
                        "category": "alerts",
                        "services": ["notify-service"],
                        "keywords": ["NotifySendFailureRateHigh"],
                    },
                    {
                        "id": "logs-notify",
                        "category": "logs",
                        "services": ["notify-service"],
                        "keywords": ["rate limiter rejected"],
                    },
                    {
                        "id": "changes-notify",
                        "category": "changes",
                        "services": ["notify-service"],
                        "keywords": ["CHG-NOTIFY-1301"],
                    },
                ],
                "tags": ["synthetic", "rate_limit", "single_service"],
                "notes": "合成单服务场景：起始服务即可取全证据。",
            }
        ],
    )


def build_default_scenarios() -> list[SyntheticScenario]:
    return [
        _cache_stampede_scenario(),
        _ledger_lock_scenario(),
        _report_memory_scenario(),
        _search_index_scenario(),
        _auth_token_scenario(),
        _billing_timeout_scenario(),
        _stock_pool_scenario(),
        _recommend_schema_scenario(),
        _analytics_disk_scenario(),
        _checkout_cpu_scenario(),
        _profile_cache_scenario(),
        _tax_deadline_scenario(),
        _notification_rate_scenario(),
    ]


def write_scenarios(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    dataset_path: str | Path = DEFAULT_DATASET,
) -> dict:
    output_root = Path(output_dir)
    dataset_file = Path(dataset_path)
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    scenarios = build_default_scenarios()
    cases: list[dict] = []
    written_incidents = []
    for scenario in scenarios:
        scenario.builder.write(output_root)
        written_incidents.append(scenario.builder.incident_id)
        for case_data in scenario.cases:
            case = IncidentCase.model_validate(case_data)
            cases.append(case.model_dump(mode="json", exclude_none=True))
    dataset_file.write_text(
        "".join(
            json.dumps(case, ensure_ascii=False) + "\n" for case in cases
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_root),
        "dataset": str(dataset_file),
        "incidents": written_incidents,
        "cases": len(cases),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic replay windows for Harness experiments"
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    args = parser.parse_args()
    summary = write_scenarios(args.output_dir, args.dataset)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
