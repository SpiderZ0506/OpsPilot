"""录制回放数据源。

读取 `scripts/record_incident.py` 生成的目录：
    meta.json / alerts.jsonl / metrics.jsonl / logs.jsonl / changes.jsonl / topology.json

时间窗以 meta.window_end 作为“当前时刻”，因此录制数据可以在任何时间回放，
“最近1小时/今天/本月”等查询仍然成立。
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.tools.telemetry import (
    format_ts,
    normalize_service_name,
    parse_ts,
    resolve_time_window,
    summarize_series,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(get_abs_path(str(path)))


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[replay] 读取 {path} 失败：{exc}")
        return {}


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    try:
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    rows.append(item)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[replay] 读取 {path} 失败：{exc}")
    return rows


class ReplayProvider:
    def __init__(
        self,
        replay_dir: str | Path,
        incident_id: str | None = None,
        timezone_name: str = "Asia/Shanghai",
    ):
        self.replay_dir = _resolve_path(replay_dir)
        self.incident_id = (incident_id or "").strip() or None
        self.timezone_name = timezone_name
        self.available = False
        self.meta: dict = {}
        self._window_end: datetime | None = None
        self._reverse_service_map: dict[str, str] = {}
        self._metric_units: dict[str, str] = {}
        self._topology: dict[str, dict] = {}
        self._alerts: list[dict] = []
        self._metrics: dict[str, dict[str, list[tuple[datetime, float, str | None]]]] = {}
        self._logs: list[dict] = []
        self._changes: list[dict] = []

        incident_dir = self._select_incident_dir()
        if incident_dir is None:
            logger.info(
                f"[replay] 未找到录制数据：{self.replay_dir}"
                f"（incident_id={self.incident_id or '-'}）"
            )
            return

        self._load(incident_dir)
        self.available = True
        logger.info(
            f"[replay] 已加载录制数据 {incident_dir.name}："
            f"metrics={sum(len(v) for m in self._metrics.values() for v in m.values())} "
            f"alerts={len(self._alerts)} logs={len(self._logs)} "
            f"changes={len(self._changes)}"
        )

    @property
    def services(self) -> tuple[str, ...]:
        """Canonical service names present in the loaded topology snapshot."""
        return tuple(sorted(self._topology))

    def _select_incident_dir(self) -> Path | None:
        candidates: list[Path] = []
        if (self.replay_dir / "meta.json").exists():
            candidates.append(self.replay_dir)
        if self.replay_dir.exists():
            candidates.extend(
                path.parent for path in self.replay_dir.glob("*/meta.json")
            )

        records: list[tuple[datetime, Path, dict]] = []
        for path in candidates:
            meta = _load_json(path / "meta.json")
            if self.incident_id:
                names = {path.name, str(meta.get("incident_id") or "")}
                if self.incident_id not in names:
                    continue
            stamp = meta.get("window_end") or meta.get("recorded_at")
            try:
                recorded = (
                    parse_ts(stamp)
                    if stamp
                    else datetime.min.replace(tzinfo=timezone.utc)
                )
            except Exception:  # noqa: BLE001
                recorded = datetime.min.replace(tzinfo=timezone.utc)
            records.append((recorded, path, meta))

        if not records:
            return None
        records.sort(key=lambda item: item[0], reverse=True)
        _, path, meta = records[0]
        self.meta = meta
        return path

    def _canonical_service(self, value: Any) -> str:
        """录制行可能使用后端名（checkoutservice），元数据里记录的是规范名。"""
        name = normalize_service_name(str(value or ""))
        return self._reverse_service_map.get(name, name)

    def _load(self, incident_dir: Path) -> None:
        self.meta = _load_json(incident_dir / "meta.json") or self.meta
        self.timezone_name = str(
            self.meta.get("timezone") or self.timezone_name
        )
        service_map = self.meta.get("service_map") or {}
        if isinstance(service_map, dict):
            # 兼容直接使用后端名录制的数据；规范名本身不参与映射
            self._reverse_service_map = {
                normalize_service_name(str(value)): normalize_service_name(str(key))
                for key, value in service_map.items()
            }
        units = self.meta.get("metric_units") or {}
        if isinstance(units, dict):
            self._metric_units = {str(key): str(value) for key, value in units.items()}

        stamp = self.meta.get("window_end") or self.meta.get("recorded_at")
        self._window_end = parse_ts(stamp) if stamp else None

        topology = _load_json(incident_dir / "topology.json")
        if topology and "services" in topology and isinstance(topology["services"], dict):
            topology = topology["services"]
        self._topology = topology if isinstance(topology, dict) else {}

        for row in _load_jsonl(incident_dir / "alerts.jsonl"):
            service = self._canonical_service(row.get("service"))
            starts_at = row.get("starts_at") or row.get("startsAt")
            if not service or not starts_at:
                continue
            self._alerts.append(
                {
                    "service": service,
                    "name": str(row.get("name") or row.get("alertname") or "alert"),
                    "severity": str(row.get("severity") or "warning").lower(),
                    "description": str(
                        row.get("description")
                        or row.get("summary")
                        or row.get("annotations", {}).get("description", "")
                    ),
                    "starts_at": parse_ts(starts_at),
                    "ends_at": parse_ts(row["ends_at"])
                    if row.get("ends_at")
                    else None,
                    "status": str(row.get("status") or "active"),
                    "labels": row.get("labels") or {},
                }
            )

        for row in _load_jsonl(incident_dir / "metrics.jsonl"):
            service = self._canonical_service(row.get("service"))
            metric = str(row.get("metric") or row.get("name") or "")
            stamp = row.get("ts") or row.get("timestamp")
            value = row.get("value")
            if not service or not metric or stamp is None or value is None:
                continue
            try:
                point = (parse_ts(stamp), float(value), row.get("unit"))
            except (TypeError, ValueError):
                continue
            self._metrics.setdefault(service, {}).setdefault(metric, []).append(point)

        for row in _load_jsonl(incident_dir / "logs.jsonl"):
            service = self._canonical_service(row.get("service"))
            stamp = row.get("ts") or row.get("timestamp")
            if not service or stamp is None:
                continue
            self._logs.append(
                {
                    "service": service,
                    "ts": parse_ts(stamp),
                    "level": str(row.get("level") or "ERROR").upper(),
                    "template": str(
                        row.get("template")
                        or row.get("message")
                        or row.get("line")
                        or ""
                    ),
                    "count": int(row.get("count") or 1),
                }
            )

        for row in _load_jsonl(incident_dir / "changes.jsonl"):
            service = self._canonical_service(row.get("service"))
            stamp = row.get("started_at") or row.get("ts")
            if not service or not stamp:
                continue
            item = dict(row)
            item["service"] = service
            item["_started_at"] = parse_ts(stamp)
            self._changes.append(item)

    def _window(self, time_range: str) -> tuple[datetime, datetime]:
        if self._window_end is None:
            raise ValueError("录制数据缺少 window_end")
        return resolve_time_window(
            time_range,
            self._window_end,
            self.timezone_name,
        )

    def get_alerts(self, service: str, time_range: str) -> dict | None:
        name = self._canonical_service(service)
        try:
            start, end = self._window(time_range)
        except ValueError:
            return None
        if not end:
            return None

        selected = [
            alert
            for alert in self._alerts
            if alert["service"] == name
            and alert["starts_at"] <= end
            and (alert["ends_at"] is None or alert["ends_at"] >= start)
        ]
        if not selected:
            return None

        selected.sort(key=lambda item: item["starts_at"], reverse=True)
        critical = sum(
            1 for alert in selected if alert["severity"] in ("critical", "error", "fatal")
        )
        warning = sum(
            1 for alert in selected if alert["severity"] not in ("critical", "error", "fatal")
        )
        return {
            "service": name,
            "time_range": time_range,
            "window": {"start": format_ts(start), "end": format_ts(end)},
            "critical": critical,
            "warning": warning,
            "total": len(selected),
            "alerts": [
                {
                    "name": alert["name"],
                    "severity": alert["severity"],
                    "description": alert["description"],
                    "starts_at": format_ts(alert["starts_at"]),
                    "ends_at": format_ts(alert["ends_at"]) if alert["ends_at"] else None,
                    "status": alert["status"],
                }
                for alert in selected[:20]
            ],
            "source": "replay",
        }

    def get_metrics(self, service: str, time_range: str) -> dict | None:
        name = self._canonical_service(service)
        try:
            start, end = self._window(time_range)
        except ValueError:
            return None

        metric_groups = self._metrics.get(name, {})
        summaries: dict[str, dict] = {}
        for metric, points in metric_groups.items():
            selected = [
                (stamp, value)
                for stamp, value, _unit in points
                if start <= stamp <= end
            ]
            if not selected:
                continue
            unit = self._metric_units.get(metric)
            if not unit:
                unit = next(
                    (item_unit for stamp, _value, item_unit in points if item_unit),
                    None,
                )
            summary = summarize_series(selected, unit=unit)
            if summary:
                summaries[metric] = summary

        if not summaries:
            return None
        return {
            "service": name,
            "time_range": time_range,
            "window": {"start": format_ts(start), "end": format_ts(end)},
            "metrics": summaries,
            "source": "replay",
        }

    def get_logs(self, service: str, time_range: str) -> dict | None:
        name = self._canonical_service(service)
        try:
            start, end = self._window(time_range)
        except ValueError:
            return None

        counts: dict[str, int] = defaultdict(int)
        samples: dict[str, str] = {}
        total = 0
        for row in self._logs:
            if row["service"] != name:
                continue
            if not (start <= row["ts"] <= end):
                continue
            template = row["template"].strip()
            if not template:
                continue
            counts[template] += row["count"]
            samples.setdefault(template, template)
            total += row["count"]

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
                f"窗口内共 {total} 条错误日志，Top 模板："
                + "；".join(f"{template}（{count} 次）" for template, count in top[:3])
            ),
            "source": "replay",
        }

    def get_topology(self, service: str) -> dict | None:
        name = self._canonical_service(service)
        data = self._topology.get(name)
        return data if isinstance(data, dict) else None

    def get_changes(self, service: str, time_range: str) -> list[dict] | None:
        name = self._canonical_service(service)
        try:
            start, end = self._window(time_range)
        except ValueError:
            return None

        selected = [
            row
            for row in self._changes
            if row["service"] == name and start <= row["_started_at"] <= end
        ]
        if not selected:
            return None
        selected.sort(key=lambda item: item["_started_at"])
        return [
            {key: value for key, value in row.items() if not key.startswith("_")}
            for row in selected
        ]
