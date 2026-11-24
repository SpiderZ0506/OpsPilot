"""内置 fixture 数据源。

仅用于单测、无外部依赖演示，以及 replay 数据缺失时的兜底；不是生产路径。
"""

from __future__ import annotations

from copy import deepcopy

from agent.tools.telemetry import normalize_service_name


class FixtureProvider:
    def __init__(
        self,
        alert_data: dict,
        metric_data: dict,
        log_data: dict,
        topology_data: dict,
        change_data: dict,
    ):
        self._alerts = alert_data or {}
        self._metrics = metric_data or {}
        self._logs = log_data or {}
        self._topology = topology_data or {}
        self._changes = change_data or {}

    def get_alerts(self, service: str, time_range: str) -> dict | None:
        name = normalize_service_name(service)
        data = self._alerts.get(name, {}).get(time_range)
        return deepcopy(data) if data else None

    def get_metrics(self, service: str, time_range: str) -> dict | None:
        name = normalize_service_name(service)
        data = self._metrics.get(name, {}).get(time_range)
        return deepcopy(data) if data else None

    def get_logs(self, service: str, time_range: str) -> dict | None:
        name = normalize_service_name(service)
        data = self._logs.get(name, {}).get(time_range)
        return deepcopy(data) if data else None

    def get_topology(self, service: str) -> dict | None:
        name = normalize_service_name(service)
        data = self._topology.get(name)
        return deepcopy(data) if data else None

    def get_changes(self, service: str, time_range: str) -> list[dict] | None:
        name = normalize_service_name(service)
        data = self._changes.get(name, {}).get(time_range)
        if not data:
            return None
        return deepcopy(data)
