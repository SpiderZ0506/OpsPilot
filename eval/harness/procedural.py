"""Procedural (randomized) synthetic incident scenarios for Harness training.

Generates deterministic, oracle-solvable replay windows with randomized
service names, topologies, fault profiles, distractors, time windows, and
evidence specifications. Generated scenarios are separate from handcrafted and
real test windows and are split by unique incident_id.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from eval.harness.synthesize import ReplayWindowBuilder, SyntheticScenario
from eval.schemas import IncidentCase

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval" / "harness" / "scenarios_procedural"
DEFAULT_DATASET = PROJECT_ROOT / "eval" / "datasets" / "procedural_incidents.jsonl"
DEFAULT_COUNT = 80
DEFAULT_SEED = 42

NAME_PREFIXES = (
    "alpha", "bravo", "delta", "nova", "orbit", "pulse", "ember", "quartz",
    "vector", "helix", "prism", "cobalt", "atlas", "vertex", "lumen", "sable",
    "fjord", "nimbus", "onyx", "rune", "sage", "tango", "umbra", "xenon",
    "kappa", "sigma", "omega", "aria", "bolt", "flux", "glyph", "harbor",
    "iris", "juno", "kilo", "lyra", "mako", "nori", "opal", "pyro", "raven",
    "solar", "terra", "ultra", "vivid", "wisp", "yond", "zephyr", "amber",
    "bison", "cedar", "dune", "echo", "flint", "grove", "haven", "ivory",
)
NAME_SUFFIXES = (
    "service", "api", "gateway", "engine", "store", "worker", "hub", "node",
    "proxy", "backend",
)
HELDOUT_SERVICE_NAMES = {
    "gateway-service", "order-service", "payment-service", "inventory-service",
    "user-service", "catalog-service", "cache-service", "report-service",
    "web-gateway", "search-service", "index-service", "auth-service",
    "edge-gateway", "ledger-service", "notify-service", "audit-service",
    "api-gateway", "session-service", "profile-service", "checkout-service",
    "billing-service", "tax-service", "notification-service",
    "storefront-gateway", "catalog-api", "stock-service",
    "recommend-service", "feature-store", "ads-service", "ingest-gateway",
    "transform-service", "storage-service", "query-service", "metrics-service",
    "event-bus",
}
MIDDLEWARE_CHOICES = ("Envoy", "Valkey", "PostgreSQL", "Kafka", "Redis")


@dataclass(frozen=True)
class FaultProfile:
    fault_type: str
    alert_suffix: str
    alert_desc: str
    alert_keyword: str
    log_template: str
    log_keyword: str
    change_type: str
    change_desc: str
    metric_names: tuple[str, str]
    metric_keywords: tuple[str, ...]
    fault_keywords: tuple[str, ...]
    has_change: bool = True


FAULT_PROFILES = (
    FaultProfile(
        fault_type="service_failure",
        alert_suffix="HighErrorRate",
        alert_desc="最近 2 分钟 {short} 错误率 100%。",
        alert_keyword="错误率",
        log_template="request failed: invalid token for {service}",
        log_keyword="invalid token",
        change_type="config",
        change_desc="注入故障：{short}Failure=100%",
        metric_names=("error_rate", "rt"),
        metric_keywords=("error_rate", "错误率"),
        fault_keywords=("失败", "错误率", "invalid token"),
    ),
    FaultProfile(
        fault_type="cpu_throttling",
        alert_suffix="CpuThrottling",
        alert_desc="最近 2 分钟 {short} CPU 限流比例 68%。",
        alert_keyword="CPU",
        log_template="cpu throttling detected: cgroup quota exceeded on {service}",
        log_keyword="cpu throttling",
        change_type="config",
        change_desc="将 {short} CPU limit 降为 1 核，触发限流。",
        metric_names=("cpu_usage", "error_rate"),
        metric_keywords=("cpu_usage", "error_rate"),
        fault_keywords=("CPU", "限流", "throttling"),
    ),
    FaultProfile(
        fault_type="memory_leak",
        alert_suffix="WorkerOom",
        alert_desc="最近 2 分钟 {short} 内存使用率 98%。",
        alert_keyword="内存",
        log_template="java.lang.OutOfMemoryError: Java heap space in {service}",
        log_keyword="OutOfMemoryError",
        change_type="deployment",
        change_desc="发布 {short} 缓存对象未释放，导致内存泄漏。",
        metric_names=("memory_usage", "error_rate"),
        metric_keywords=("memory_usage", "error_rate"),
        fault_keywords=("OOM", "OutOfMemory", "内存"),
    ),
    FaultProfile(
        fault_type="db_lock_contention",
        alert_suffix="LockWait",
        alert_desc="最近 2 分钟 {short} 出现锁等待日志。",
        alert_keyword="锁等待",
        log_template="lock wait timeout: relation {short}_entries awaits ACCESS EXCLUSIVE lock",
        log_keyword="ACCESS EXCLUSIVE",
        change_type="config",
        change_desc="调整 {short} 批量事务范围过大，导致锁等待。",
        metric_names=("rt", "error_rate"),
        metric_keywords=("rt", "error_rate"),
        fault_keywords=("锁等待", "lock wait", "ACCESS EXCLUSIVE"),
    ),
    FaultProfile(
        fault_type="cache_stampede",
        alert_suffix="CacheMissRateHigh",
        alert_desc="最近 2 分钟 {short} 缓存未命中率 92%。",
        alert_keyword="缓存",
        log_template="cache miss storm detected on {service}: eviction storm",
        log_keyword="cache miss storm",
        change_type="config",
        change_desc="将 {short} cache TTL 调整为 5s，触发缓存击穿。",
        metric_names=("rt", "error_rate"),
        metric_keywords=("rt", "error_rate"),
        fault_keywords=("缓存击穿", "cache miss", "TTL"),
    ),
    FaultProfile(
        fault_type="dependency_timeout",
        alert_suffix="ProviderTimeout",
        alert_desc="最近 2 分钟 {short} 调用依赖超时。",
        alert_keyword="超时",
        log_template="upstream {dep} timeout after 5000ms from {service}",
        log_keyword="timeout after 5000ms",
        change_type="config",
        change_desc="外部依赖超时阈值调整。",
        metric_names=("rt", "error_rate"),
        metric_keywords=("rt", "error_rate"),
        fault_keywords=("超时", "timeout", "504"),
        has_change=False,
    ),
    FaultProfile(
        fault_type="connection_pool_exhaustion",
        alert_suffix="DbConnectionPoolExhausted",
        alert_desc="最近 2 分钟 {short} 连接池等待队列 50。",
        alert_keyword="连接池",
        log_template="pool exhausted on {service}: active=50 max=50 wait_ms=3200",
        log_keyword="pool exhausted",
        change_type="config",
        change_desc="将 {short} 连接池上限从 200 降为 50。",
        metric_names=("rt", "error_rate"),
        metric_keywords=("rt", "error_rate"),
        fault_keywords=("连接池", "connection pool", "耗尽"),
    ),
    FaultProfile(
        fault_type="schema_mismatch",
        alert_suffix="SchemaValidationFailed",
        alert_desc="最近 2 分钟 {short} schema 校验失败。",
        alert_keyword="schema",
        log_template="missing column feature_x in schema for {service}",
        log_keyword="missing column",
        change_type="deployment",
        change_desc="发布删除 {short} 字段，导致 schema 不兼容。",
        metric_names=("error_rate", "rt"),
        metric_keywords=("error_rate", "rt"),
        fault_keywords=("schema", "字段", "missing column"),
    ),
    FaultProfile(
        fault_type="rate_limit_misconfig",
        alert_suffix="RateLimitRejected",
        alert_desc="最近 2 分钟 {short} 请求被限流拒绝 60%。",
        alert_keyword="限流",
        log_template="rate limiter rejected outbound messages on {service}: limit=10/s",
        log_keyword="rate limiter rejected",
        change_type="config",
        change_desc="将 {short} 速率限制从 1000/s 误配为 10/s。",
        metric_names=("error_rate", "rt"),
        metric_keywords=("error_rate", "rt"),
        fault_keywords=("限流", "rate limiter", "速率限制"),
    ),
    FaultProfile(
        fault_type="disk_io_saturation",
        alert_suffix="StorageIoLatencyHigh",
        alert_desc="最近 2 分钟 {short} 磁盘 IO 等待 95%。",
        alert_keyword="磁盘",
        log_template="disk io saturation on {service}: iowait 92% on volume /data",
        log_keyword="disk io saturation",
        change_type="config",
        change_desc="调低 {short} 磁盘 IO 限速阈值并启用同步刷盘。",
        metric_names=("rt", "error_rate"),
        metric_keywords=("rt", "error_rate"),
        fault_keywords=("IO", "iowait", "磁盘"),
    ),
    FaultProfile(
        fault_type="token_validation_regression",
        alert_suffix="TokenValidationFailure",
        alert_desc="最近 2 分钟 {short} token 校验失败。",
        alert_keyword="token",
        log_template="token validation failed: clock skew 7s exceeds allowed 5s in {service}",
        log_keyword="clock skew",
        change_type="deployment",
        change_desc="调整 {short} JWT 时钟偏移阈值从 60s 为 5s。",
        metric_names=("error_rate", "rt"),
        metric_keywords=("error_rate", "rt"),
        fault_keywords=("时钟偏移", "clock skew", "token"),
    ),
    FaultProfile(
        fault_type="contract_regression",
        alert_suffix="ContractRejected",
        alert_desc="最近 2 分钟 {short} 契约校验失败。",
        alert_keyword="契约",
        log_template="contract mismatch: schema version incompatible for {service}",
        log_keyword="incompatible",
        change_type="deployment",
        change_desc="发布 {short} 新契约版本，调用方仍使用旧字段。",
        metric_names=("error_rate", "rt"),
        metric_keywords=("error_rate", "rt"),
        fault_keywords=("契约", "contract", "不兼容"),
    ),
)

QUERY_TEMPLATES = (
    "分析 {service} {time_range}的异常，定位根因并收集证据。",
    "排查 {service} {time_range}的故障，关联上下游服务并收集证据。",
    "{service} {time_range}出现异常，请分析原因并给出证据。",
    "复盘 {service} {time_range}的故障，定位根因并收集证据。",
)


def _pascal(service: str) -> str:
    return "".join(part.capitalize() for part in service.split("-"))


def _short(service: str) -> str:
    return service.split("-")[0]


def _random_service_names(rng: random.Random, count: int) -> list[str]:
    names: list[str] = []
    while len(names) < count:
        name = f"{rng.choice(NAME_PREFIXES)}-{rng.choice(NAME_SUFFIXES)}"
        if name in HELDOUT_SERVICE_NAMES or name in names:
            continue
        names.append(name)
    return names


def _build_topology(
    services: list[str],
    rng: random.Random,
    required_edges: list[tuple[str, str]],
) -> dict[str, dict[str, Any]]:
    topology = {
        service: {
            "role": f"{service} component",
            "upstream": [],
            "downstream": [],
            "middleware": [],
        }
        for service in services
    }
    connected: set[str] = set()
    for source, target in required_edges:
        if target not in topology[source]["downstream"]:
            topology[source]["downstream"].append(target)
        if source not in topology[target]["upstream"]:
            topology[target]["upstream"].append(source)
        connected.update((source, target))
    if not connected:
        connected.add(services[0])
    remaining = [service for service in services if service not in connected]
    while remaining:
        node = remaining.pop()
        anchor = rng.choice(sorted(connected))
        if rng.random() < 0.5:
            topology[anchor]["downstream"].append(node)
            topology[node]["upstream"].append(anchor)
        else:
            topology[node]["downstream"].append(anchor)
            topology[anchor]["upstream"].append(node)
        connected.add(node)
    for service in services:
        if rng.random() < 0.35:
            topology[service]["middleware"].append(rng.choice(MIDDLEWARE_CHOICES))
    return topology


class ScenarioState:
    def __init__(
        self,
        rng: random.Random,
        index: int,
        seed: int,
        profile: FaultProfile,
        pattern: str,
        services: list[str],
        topology: dict[str, dict[str, Any]],
        root: str,
        start: str,
    ) -> None:
        self.rng = rng
        self.index = index
        self.seed = seed
        self.profile = profile
        self.pattern = pattern
        self.services = services
        self.topology = topology
        self.root = root
        self.start = start
        self.used_change_ids: set[str] = set()
        day = rng.randint(1, 28)
        start_hour = rng.randint(0, 21)
        start_time = datetime.fromisoformat(
            f"2026-12-{day:02d}T{start_hour:02d}:{rng.randint(0, 59):02d}:00+08:00"
        )
        end_time = start_time + timedelta(hours=1)
        self.window_start = start_time
        self.window_end = end_time
        self.builder = ReplayWindowBuilder(
            f"proc-s{seed}-{index:04d}-{pattern}-{profile.fault_type}",
            window_start=start_time.isoformat(),
            window_end=end_time.isoformat(),
            topology=topology,
            description=(
                f"程序化合成场景 seed={seed} index={index} "
                f"pattern={pattern} fault={profile.fault_type}"
            ),
        )
        self.units: list[dict[str, Any]] = []

    def new_change_id(self, service: str) -> str:
        prefix = _short(service).upper()[:6] or "SVC"
        while True:
            change_id = f"CHG-{prefix}-{self.rng.randint(1000, 9999)}"
            if change_id not in self.used_change_ids:
                self.used_change_ids.add(change_id)
                return change_id

    def add_profile_evidence(
        self,
        service: str,
        *,
        include_change: bool,
    ) -> dict[str, str]:
        profile = self.profile
        short = _short(service)
        alert_name = f"{_pascal(service)}{profile.alert_suffix}"
        alert_desc = profile.alert_desc.format(short=short, service=service)
        self.builder.add_alert(
            service,
            alert_name,
            "critical",
            alert_desc,
            starts_at=self.builder.before_end(self.rng.randint(10, 18)),
        )
        other = self.rng.choice(
            [candidate for candidate in self.services if candidate != service]
            or [service]
        )
        log_text = profile.log_template.format(
            service=service,
            short=short,
            dep=other,
        )
        self.builder.add_log(
            service,
            log_text,
            count=self.rng.randint(40, 500),
            ts=self.builder.before_end(self.rng.randint(6, 12)),
        )
        for metric in profile.metric_names:
            if metric == "cpu_usage":
                values = [40, 55, 88, 96, 90]
                unit = "%"
            elif metric == "memory_usage":
                values = [55, 62, 78, 92, 98]
                unit = "%"
            elif metric == "rt":
                values = [60, 90, 450, 900, 760]
                unit = "ms"
            else:
                values = [0.01, 0.02, 0.12, 0.24, 0.2]
                unit = "%"
            jittered = [
                round(value * self.rng.uniform(0.85, 1.15), 2)
                for value in values
            ]
            self.builder.add_metric_series(
                service,
                metric,
                jittered,
                unit=unit,
            )
        change_id = ""
        if include_change:
            change_id = self.new_change_id(service)
            self.builder.add_change(
                service,
                change_id,
                profile.change_type,
                profile.change_desc.format(short=short, service=service),
                started_at=self.builder.at(self.rng.randint(12, 30)),
            )
        return {
            "alert_name": alert_name,
            "log_keyword": profile.log_keyword,
            "change_id": change_id,
        }

    def add_baseline_metrics_and_distractors(
        self,
        *,
        exclude_services: set[str],
        include_metrics_for: set[str] | None = None,
    ) -> None:
        metric_targets = set(self.services) if include_metrics_for is None else set(include_metrics_for)
        for service in sorted(metric_targets):
            existing = {
                row["metric"]
                for row in self.builder.metrics
                if row["service"] == service
            }
            for metric, values, unit in (
                ("error_rate", [0.001, 0.001, 0.002, 0.001, 0.001], "%"),
                ("rt", [40, 42, 44, 43, 42], "ms"),
            ):
                if service == self.root and metric in self.profile.metric_names:
                    continue
                if metric in existing:
                    continue
                self.builder.add_metric_series(
                    service,
                    metric,
                    [
                        round(value * self.rng.uniform(0.9, 1.1), 3)
                        for value in values
                    ],
                    unit=unit,
                )
        distractors = [
            service
            for service in self.services
            if service not in exclude_services
        ]
        if distractors and self.rng.random() < 0.7:
            distractor = self.rng.choice(distractors)
            self.builder.add_alert(
                distractor,
                f"{_pascal(distractor)}MaintenanceNotice",
                "warning",
                "例行维护提示，与当前故障无关。",
                starts_at=self.builder.before_end(self.rng.randint(20, 35)),
            )
        if distractors and self.rng.random() < 0.5:
            distractor = self.rng.choice(distractors)
            self.builder.add_change(
                distractor,
                self.new_change_id(distractor),
                "deployment",
                "例行发布，无异常。",
                started_at=self.builder.at(self.rng.randint(8, 35)),
            )

    def add_unit(
        self,
        unit_id: str,
        category: str,
        services: list[str],
        *,
        keywords: list[str] | None = None,
        keywords_all: list[str] | None = None,
    ) -> None:
        unit: dict[str, Any] = {
            "id": unit_id,
            "category": category,
            "services": services,
        }
        if keywords:
            unit["keywords"] = keywords
        if keywords_all:
            unit["keywords_all"] = keywords_all
        self.units.append(unit)

    def build_case(self, query: str, time_range: str) -> dict[str, Any]:
        evidence_required: dict[str, list[str]] = {}
        for unit in self.units:
            category = unit["category"]
            keywords = list(unit.get("keywords") or []) + list(
                unit.get("keywords_all") or []
            )
            evidence_required.setdefault(category, [])
            for keyword in keywords:
                if keyword not in evidence_required[category]:
                    evidence_required[category].append(keyword)
        incident_id = self.builder.incident_id
        profile = self.profile
        return {
            "id": f"proc-{self.seed}-{self.index:04d}",
            "incident_id": incident_id,
            "query": query,
            "root_cause_service": self.root,
            "fault_type": profile.fault_type,
            "root_cause_keywords": [self.root, _short(self.root)],
            "fault_type_keywords": list(profile.fault_keywords),
            "evidence_required": evidence_required,
            "evidence_spec": self.units,
            "tags": ["procedural", self.pattern, profile.fault_type],
            "notes": (
                f"程序化生成：seed={self.seed}, pattern={self.pattern}, "
                f"root={self.root}, start={self.start}, time_range={time_range}"
            ),
        }


def _generate_one(
    rng: random.Random,
    index: int,
    seed: int,
) -> SyntheticScenario:
    profile = rng.choice(FAULT_PROFILES)
    pattern = rng.choices(
        ["single", "adjacent", "root_start", "two_hop"],
        weights=[0.25, 0.42, 0.2, 0.13],
        k=1,
    )[0]
    n_services = rng.randint(3, 5)
    services = _random_service_names(rng, n_services)
    if pattern == "single":
        root = start = services[0]
        topology = _build_topology(services, rng, [])
    elif pattern == "adjacent":
        start, root = services[0], services[1]
        if rng.random() < 0.6:
            required = [(start, root)]
        else:
            required = [(root, start)]
        topology = _build_topology(services, rng, required)
    elif pattern == "root_start":
        root = start = services[0]
        child = services[1]
        topology = _build_topology(services, rng, [(root, child)])
    else:
        start, mid, root = services[0], services[1], services[2]
        topology = _build_topology(services, rng, [(start, mid), (mid, root)])
        child = None

    state = ScenarioState(
        rng, index, seed, profile, pattern, services, topology, root, start
    )
    time_range = "今天" if rng.random() < 0.2 else "最近1小时"
    query = rng.choice(QUERY_TEMPLATES).format(
        service=start,
        time_range=time_range,
    )

    if pattern == "single":
        evidence = state.add_profile_evidence(
            root,
            include_change=profile.has_change,
        )
        state.add_unit(
            "metrics-root",
            "metrics",
            [root],
            keywords=list(profile.metric_keywords),
        )
        state.add_unit(
            "alerts-root",
            "alerts",
            [root],
            keywords=[evidence["alert_name"], profile.alert_keyword],
        )
        state.add_unit(
            "logs-root",
            "logs",
            [root],
            keywords=[evidence["log_keyword"]],
        )
        if profile.has_change:
            state.add_unit(
                "changes-root",
                "changes",
                [root],
                keywords=[evidence["change_id"]],
            )
        state.add_baseline_metrics_and_distractors(
            exclude_services={root},
        )
    elif pattern == "adjacent":
        evidence = state.add_profile_evidence(
            root,
            include_change=profile.has_change,
        )
        start_log_keyword = f"{root} returned 503"
        state.builder.add_log(
            start,
            f"error calling {root}: {root} returned 503",
            count=rng.randint(20, 200),
            ts=state.builder.before_end(rng.randint(6, 10)),
        )
        state.add_unit(
            "topology-path",
            "topology",
            [start],
            keywords=[root],
        )
        state.add_unit(
            "logs-start",
            "logs",
            [start],
            keywords=[start_log_keyword],
        )
        state.add_unit(
            "metrics-root",
            "metrics",
            [root],
            keywords=list(profile.metric_keywords),
        )
        state.add_unit(
            "alerts-root",
            "alerts",
            [root],
            keywords=[evidence["alert_name"], profile.alert_keyword],
        )
        state.add_unit(
            "logs-root",
            "logs",
            [root],
            keywords=[evidence["log_keyword"]],
        )
        if profile.has_change:
            state.add_unit(
                "changes-root",
                "changes",
                [root],
                keywords=[evidence["change_id"]],
            )
        state.add_baseline_metrics_and_distractors(
            exclude_services={root, start},
        )
    elif pattern == "root_start":
        evidence = state.add_profile_evidence(root, include_change=False)
        child_log_keyword = "dependency config invalid"
        state.builder.add_log(
            child,
            f"{child} failed to connect to {root}: {child_log_keyword}",
            count=rng.randint(20, 160),
            ts=state.builder.before_end(rng.randint(6, 10)),
        )
        child_change_id = state.new_change_id(child)
        state.builder.add_change(
            child,
            child_change_id,
            "config",
            f"将 {_short(child)} 指向 {root} 的契约配置改为旧版本。",
            started_at=state.builder.at(state.rng.randint(12, 30)),
        )
        state.add_unit(
            "topology-path",
            "topology",
            [root],
            keywords=[child],
        )
        state.add_unit(
            "metrics-root",
            "metrics",
            [root],
            keywords=list(profile.metric_keywords),
        )
        state.add_unit(
            "alerts-root",
            "alerts",
            [root],
            keywords=[evidence["alert_name"], profile.alert_keyword],
        )
        state.add_unit(
            "logs-root",
            "logs",
            [root],
            keywords=[evidence["log_keyword"]],
        )
        state.add_unit(
            "logs-child",
            "logs",
            [child],
            keywords=[child_log_keyword],
        )
        state.add_unit(
            "changes-child",
            "changes",
            [child],
            keywords=[child_change_id],
        )
        state.add_baseline_metrics_and_distractors(
            exclude_services={root, child},
        )
    else:
        evidence = state.add_profile_evidence(
            root,
            include_change=profile.has_change,
        )
        state.builder.add_log(
            start,
            f"upstream {mid} timeout after 3000ms",
            count=rng.randint(20, 120),
            ts=state.builder.before_end(rng.randint(6, 10)),
        )
        state.builder.add_log(
            mid,
            f"dependency {root} failed: upstream returned 503",
            count=rng.randint(20, 120),
            ts=state.builder.before_end(rng.randint(6, 10)),
        )
        state.add_unit(
            "metrics-root",
            "metrics",
            [root],
            keywords=list(profile.metric_keywords),
        )
        state.add_unit(
            "alerts-root",
            "alerts",
            [root],
            keywords=[evidence["alert_name"], profile.alert_keyword],
        )
        state.add_unit(
            "logs-root",
            "logs",
            [root],
            keywords=[evidence["log_keyword"]],
        )
        if profile.has_change:
            state.add_unit(
                "changes-root",
                "changes",
                [root],
                keywords=[evidence["change_id"]],
            )
        state.add_baseline_metrics_and_distractors(
            exclude_services={root, start, mid},
        )

    case_data = state.build_case(query, time_range)
    IncidentCase.model_validate(case_data)
    return SyntheticScenario(builder=state.builder, cases=[case_data])


def build_procedural_scenarios(
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
) -> list[SyntheticScenario]:
    if count < 1:
        raise ValueError("count must be at least 1")
    rng = random.Random(seed)
    return [_generate_one(rng, index, seed) for index in range(count)]


def write_procedural_scenarios(
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    dataset_path: str | Path = DEFAULT_DATASET,
) -> dict[str, Any]:
    scenarios = build_procedural_scenarios(count=count, seed=seed)
    output_root = Path(output_dir)
    dataset_file = Path(dataset_path)
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    pattern_counts: dict[str, int] = {}
    fault_counts: dict[str, int] = {}
    for scenario in scenarios:
        scenario.builder.write(output_root)
        pattern = scenario.cases[0]["tags"][1]
        profile_fault = scenario.cases[0]["fault_type"]
        pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
        fault_counts[profile_fault] = fault_counts.get(profile_fault, 0) + 1
        for case_data in scenario.cases:
            case = IncidentCase.model_validate(case_data)
            cases.append(case.model_dump(mode="json", exclude_none=True))
    dataset_file.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases),
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_root),
        "dataset": str(dataset_file),
        "incidents": len(scenarios),
        "cases": len(cases),
        "seed": seed,
        "pattern_counts": pattern_counts,
        "fault_counts": fault_counts,
    }


def validate_procedural_dataset(
    dataset_path: str | Path = DEFAULT_DATASET,
    data_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    max_tool_calls: int = 6,
    limit: int | None = None,
) -> dict[str, Any]:
    from eval.harness.incident_env import IncidentToolEnv, load_episodes
    from eval.harness.policies import OraclePolicy, optimal_plan, run_episode

    episodes = load_episodes(dataset_path, data_dir)
    if limit is not None:
        episodes = episodes[:limit]
    environment = IncidentToolEnv(data_dir, max_tool_calls=max_tool_calls)
    failures = []
    coverages = []
    tool_calls = []
    for episode in episodes:
        result = run_episode(
            environment,
            OraclePolicy(optimal_plan(environment, episode)),
            episode,
        )
        coverages.append(result["grounded_evidence_coverage"])
        tool_calls.append(result["tool_calls"])
        if (
            result["grounded_evidence_coverage"] < 1.0
            or result["tool_calls"] > max_tool_calls
        ):
            failures.append(
                {
                    "case_id": episode.case.id,
                    "incident_id": episode.case.incident_id,
                    "coverage": result["grounded_evidence_coverage"],
                    "tool_calls": result["tool_calls"],
                }
            )
    return {
        "cases": len(episodes),
        "all_oracle_solved": not failures,
        "min_coverage": min(coverages) if coverages else 0.0,
        "mean_tool_calls": round(sum(tool_calls) / len(tool_calls), 4)
        if tool_calls
        else 0.0,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate randomized procedural replay scenarios for Harness training"
    )
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Replay every generated case with the exact oracle planner",
    )
    args = parser.parse_args()
    summary = write_procedural_scenarios(
        count=args.count,
        seed=args.seed,
        output_dir=args.output_dir,
        dataset_path=args.dataset,
    )
    if args.validate:
        summary["validation"] = validate_procedural_dataset(
            args.dataset,
            args.output_dir,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
