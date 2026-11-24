"""Prometheus + Alertmanager + Loki 实时数据源。

PromQL / LogQL 模板从 config/agent.yml 的 data_source.live 读取，
`{{service}}` 会替换为后端服务名（可通过 service_map 做映射）。
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import httpx

from agent.tools.telemetry import (
    format_ts,
    normalize_service_name,
    parse_ts,
    resolve_time_window,
    summarize_series,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path

_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.I,
)
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b", re.I)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?(?:ms|s|m|h|MB|GB|%)?\b")
_WS_RE = re.compile(r"\s+")


def normalize_log_template(line: str, limit: int = 300) -> str:
    text = _UUID_RE.sub("<uuid>", line or "")
    text = _IP_RE.sub("<ip>", text)
    text = _HEX_RE.sub("<hex>", text)
    text = _NUMBER_RE.sub("<n>", text)
    return _WS_RE.sub(" ", text).strip()[:limit]


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(get_abs_path(str(path)))


class LiveProvider:
    def __init__(
        self,
        config: dict,
        timezone_name: str = "Asia/Shanghai",
        fallback_topology: dict | None = None,
    ):
        config = config or {}
        self.prometheus_url = str(
            config.get("prometheus_url") or ""
        ).rstrip("/")
        self.alertmanager_url = str(
            config.get("alertmanager_url") or ""
        ).rstrip("/")
        self.loki_url = str(config.get("loki_url") or "").rstrip("/")
        self.timeout_seconds = float(config.get("timeout_seconds") or 10)
        self.timezone_name = timezone_name
        self.alert_label = str(config.get("alert_label") or "service_name")
        self.loki_query_template = str(
            config.get("loki_query_template")
            or '{service_name="{{service}}"}'
        )
        self.metric_queries = config.get("metric_queries") or {}
        self.metric_units = config.get("metric_units") or {}
        self.changes_file = config.get("changes_file") or ""
        self.topology_file = config.get("topology_file") or ""
        self._fallback_topology = fallback_topology or {}
        self._topology_cache: dict | None = None

        service_map = config.get("service_map") or {}
        self.service_map = (
            {
                normalize_service_name(str(key)): str(value)
                for key, value in service_map.items()
            }
            if isinstance(service_map, dict)
            else {}
        )
        self._client = httpx.Client(timeout=self.timeout_seconds)

    def _backend_service(self, service: str) -> str:
        canonical = normalize_service_name(service)
        return self.service_map.get(canonical, canonical)

    def _window(self, time_range: str) -> tuple[datetime, datetime]:
        return resolve_time_window(
            time_range,
            datetime.now(timezone.utc),
            self.timezone_name,
        )

    def _get_json(self, url: str, params: dict | None = None):
        response = self._client.get(url, params=params or {})
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _prom_points(payload: dict) -> list[tuple[datetime, float]]:
        results = (payload.get("data") or {}).get("result") or []
        if not results:
            return []
        values = results[0].get("values") or []
        points: list[tuple[datetime, float]] = []
        for stamp, raw_value in values:
            try:
                points.append((parse_ts(float(stamp)), float(raw_value)))
            except (TypeError, ValueError):
                continue
        return points

    def get_metrics(self, service: str, time_range: str) -> dict | None:
        if not self.prometheus_url or not self.metric_queries:
            return None
        name = normalize_service_name(service)
        backend = self._backend_service(service)
        try:
            start, end = self._window(time_range)
        except ValueError:
            return None

        step = max(15, int((end - start).total_seconds() / 60))
        summaries: dict[str, dict] = {}
        for metric, template in self.metric_queries.items():
            query = str(template).replace("{{service}}", backend)
            try:
                payload = self._get_json(
                    f"{self.prometheus_url}/api/v1/query_range",
                    {
                        "query": query,
                        "start": start.timestamp(),
                        "end": end.timestamp(),
                        "step": step,
                    },
                )
                points = self._prom_points(payload)
                if points:
                    summary = summarize_series(
                        points,
                        unit=self.metric_units.get(metric),
                    )
                    if summary:
                        summaries[str(metric)] = summary
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    f"[live] Prometheus 查询 {metric} 失败："
                    f"{type(exc).__name__}: {exc}"
                )

        if not summaries:
            return None
        return {
            "service": name,
            "time_range": time_range,
            "window": {"start": format_ts(start), "end": format_ts(end)},
            "metrics": summaries,
            "source": "prometheus",
        }

    def get_alerts(self, service: str, time_range: str) -> dict | None:
        if not self.alertmanager_url:
            return None
        name = normalize_service_name(service)
        backend = self._backend_service(service)
        try:
            start, end = self._window(time_range)
            payload = self._get_json(f"{self.alertmanager_url}/api/v2/alerts")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"[live] Alertmanager 查询失败：{type(exc).__name__}: {exc}"
            )
            return None

        alerts = payload if isinstance(payload, list) else []
        selected: list[dict] = []
        for alert in alerts:
            labels = alert.get("labels") or {}
            alert_service = normalize_service_name(
                str(
                    labels.get(self.alert_label)
                    or labels.get("service")
                    or labels.get("job")
                    or ""
                )
            )
            if alert_service != name and str(labels.get(self.alert_label)) != backend:
                continue
            starts_at = alert.get("startsAt")
            if not starts_at:
                continue
            try:
                starts = parse_ts(starts_at)
                ends = parse_ts(alert["endsAt"]) if alert.get("endsAt") else None
            except Exception:  # noqa: BLE001
                continue
            if starts > end or (ends is not None and ends < start):
                continue
            annotations = alert.get("annotations") or {}
            selected.append(
                {
                    "name": str(labels.get("alertname") or "alert"),
                    "severity": str(labels.get("severity") or "warning").lower(),
                    "description": str(
                        annotations.get("description")
                        or annotations.get("summary")
                        or ""
                    ),
                    "starts_at": format_ts(starts),
                    "ends_at": format_ts(ends) if ends else None,
                    "status": str((alert.get("status") or {}).get("state") or "active"),
                }
            )

        if not selected:
            return None
        selected.sort(key=lambda item: item["starts_at"], reverse=True)
        critical = sum(
            1
            for alert in selected
            if alert["severity"] in ("critical", "error", "fatal")
        )
        return {
            "service": name,
            "time_range": time_range,
            "window": {"start": format_ts(start), "end": format_ts(end)},
            "critical": critical,
            "warning": len(selected) - critical,
            "total": len(selected),
            "alerts": selected[:20],
            "source": "alertmanager",
        }

    def get_logs(self, service: str, time_range: str) -> dict | None:
        if not self.loki_url:
            return None
        name = normalize_service_name(service)
        backend = self._backend_service(service)
        try:
            start, end = self._window(time_range)
            query = self.loki_query_template.replace("{{service}}", backend)
            payload = self._get_json(
                f"{self.loki_url}/loki/api/v1/query_range",
                {
                    "query": query,
                    "start": int(start.timestamp() * 1e9),
                    "end": int(end.timestamp() * 1e9),
                    "limit": 500,
                    "direction": "backward",
                },
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[live] Loki 查询失败：{type(exc).__name__}: {exc}")
            return None

        counts: dict[str, int] = defaultdict(int)
        samples: dict[str, str] = {}
        total = 0
        for stream in (payload.get("data") or {}).get("result") or []:
            for stamp, line in stream.get("values") or []:
                try:
                    ts = parse_ts(int(stamp) / 1e9)
                except (TypeError, ValueError):
                    continue
                if not (start <= ts <= end):
                    continue
                template = normalize_log_template(str(line))
                if not template:
                    continue
                counts[template] += 1
                samples.setdefault(template, str(line)[:300])
                total += 1

        if not counts:
            return None
        top = sorted(counts.items(), key=lambda item: item[1], reverse=True)[:10]
        return {
            "service": name,
            "time_range": time_range,
            "window": {"start": format_ts(start), "end": format_ts(end)},
            "error_count": total,
            "top_errors": [
                {"template": template, "count": count, "sample": samples[template]}
                for template, count in top
            ],
            "summary": (
                f"窗口内共 {total} 条日志，Top 模板："
                + "；".join(f"{template}（{count} 次）" for template, count in top[:3])
            ),
            "source": "loki",
        }

    def get_changes(self, service: str, time_range: str) -> list[dict] | None:
        if not self.changes_file:
            return None
        name = normalize_service_name(service)
        path = _resolve_path(self.changes_file)
        if not path.exists():
            return None
        try:
            start, end = self._window(time_range)
        except ValueError:
            return None

        selected: list[dict] = []
        try:
            with path.open("r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if normalize_service_name(str(row.get("service") or "")) != name:
                        continue
                    stamp = row.get("started_at") or row.get("ts")
                    if not stamp:
                        continue
                    try:
                        started = parse_ts(stamp)
                    except Exception:  # noqa: BLE001
                        continue
                    if start <= started <= end:
                        selected.append(row)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[live] 读取变更文件失败：{type(exc).__name__}: {exc}")
            return None
        return selected or None

    def get_topology(self, service: str) -> dict | None:
        name = normalize_service_name(service)
        topology = self._fallback_topology
        if self.topology_file:
            if self._topology_cache is None:
                path = _resolve_path(self.topology_file)
                try:
                    with path.open("r", encoding="utf-8") as file:
                        data = json.load(file)
                    if isinstance(data, dict) and isinstance(data.get("services"), dict):
                        data = data["services"]
                    self._topology_cache = data if isinstance(data, dict) else {}
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"[live] 读取拓扑文件失败，使用内置拓扑：{exc}"
                    )
                    self._topology_cache = {}
            topology = self._topology_cache or topology
        data = topology.get(name)
        return data if isinstance(data, dict) else None
