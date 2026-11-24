"""录制一次真实故障窗口的遥测快照。

从 Prometheus / Alertmanager / Loki 轮询数据，写入 data/incidents/<id>/：
    meta.json / alerts.jsonl / metrics.jsonl / logs.jsonl / changes.jsonl / topology.json

用法（从仓库根运行）：
    python -m scripts.record_incident \
        --output data/incidents/order-pool-20261123 \
        --duration 600 --interval 15 \
        --services order-service payment-service inventory-service \
        --prometheus-url http://localhost:9090 \
        --alertmanager-url http://localhost:9093 \
        --loki-url http://localhost:3100

录制完成后把 config/agent.yml 的 data_source.mode 设为 replay（或保持 auto）并重启。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import yaml

from agent.tools.sources.live import normalize_log_template
from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path

DEFAULT_SERVICES = [
    "order-service",
    "payment-service",
    "inventory-service",
    "user-service",
    "gateway-service",
]


def _resolve_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else Path(get_abs_path(path))


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return data if isinstance(data, dict) else {}


def _parse_args() -> argparse.Namespace:
    live_conf = (agent_conf.get("data_source") or {}).get("live") or {}
    parser = argparse.ArgumentParser(description="录制真实故障遥测快照")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--duration", type=int, default=600, help="录制秒数")
    parser.add_argument("--interval", type=int, default=15, help="轮询间隔秒数")
    parser.add_argument("--services", nargs="+", default=DEFAULT_SERVICES)
    parser.add_argument(
        "--prometheus-url",
        default=str(live_conf.get("prometheus_url") or "http://localhost:9090"),
    )
    parser.add_argument(
        "--alertmanager-url",
        default=str(
            live_conf.get("alertmanager_url") or "http://localhost:9093"
        ),
    )
    parser.add_argument(
        "--loki-url",
        default=str(live_conf.get("loki_url") or "http://localhost:3100"),
    )
    parser.add_argument(
        "--query-config",
        default="deploy/record_queries.example.yml",
        help="PromQL/LogQL 模板文件",
    )
    parser.add_argument(
        "--service-map",
        default="",
        help="YAML 文件，映射 agent 服务名 -> 后端标签值，例如 {order-service: checkoutservice}",
    )
    parser.add_argument("--loki-query-template", default="")
    parser.add_argument("--alert-label", default="")
    parser.add_argument("--changes-file", default="")
    parser.add_argument("--topology-file", default="deploy/topology.example.json")
    parser.add_argument("--timezone", default=str(
        (agent_conf.get("data_source") or {}).get("timezone") or "Asia/Shanghai"
    ))
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--force", action="store_true", help="允许写入非空目录")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _get_json(
    client: httpx.Client,
    url: str,
    params: dict | None = None,
) -> dict | list | None:
    try:
        response = client.get(url, params=params or {})
        response.raise_for_status()
        return response.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[record] GET {url} 失败：{type(exc).__name__}: {exc}")
        return None


def _prom_instant(
    client: httpx.Client,
    prometheus_url: str,
    query: str,
    when: datetime,
) -> float | None:
    payload = _get_json(
        client,
        f"{prometheus_url.rstrip('/')}/api/v1/query",
        {"query": query, "time": when.timestamp()},
    )
    if not isinstance(payload, dict):
        return None
    results = (payload.get("data") or {}).get("result") or []
    if not results:
        return None
    value = results[0].get("value") or []
    if len(value) < 2:
        return None
    try:
        return float(value[1])
    except (TypeError, ValueError):
        return None


def _record_alerts(
    client: httpx.Client,
    alertmanager_url: str,
    alert_label: str,
    reverse_map: dict[str, str],
    seen: set[str],
    file,
) -> int:
    payload = _get_json(
        client,
        f"{alertmanager_url.rstrip('/')}/api/v2/alerts",
    )
    if not isinstance(payload, list):
        return 0
    written = 0
    for alert in payload:
        labels = alert.get("labels") or {}
        raw_service = str(
            labels.get(alert_label)
            or labels.get("service")
            or labels.get("job")
            or ""
        )
        service = reverse_map.get(raw_service, raw_service)
        starts_at = alert.get("startsAt")
        if not service or not starts_at:
            continue
        key = "|".join(
            [
                service,
                str(labels.get("alertname") or ""),
                str(starts_at),
                str(labels.get("severity") or ""),
            ]
        )
        if key in seen:
            continue
        seen.add(key)
        annotations = alert.get("annotations") or {}
        row = {
            "service": service,
            "name": str(labels.get("alertname") or "alert"),
            "severity": str(labels.get("severity") or "warning").lower(),
            "description": str(
                annotations.get("description")
                or annotations.get("summary")
                or ""
            ),
            "starts_at": starts_at,
            "ends_at": alert.get("endsAt"),
            "status": str((alert.get("status") or {}).get("state") or "active"),
            "labels": labels,
        }
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += 1
    file.flush()
    return written


def _record_logs(
    client: httpx.Client,
    loki_url: str,
    query_template: str,
    service: str,
    backend_service: str,
    start: datetime,
    end: datetime,
    seen: set[str],
    file,
) -> int:
    query = query_template.replace("{{service}}", backend_service)
    payload = _get_json(
        client,
        f"{loki_url.rstrip('/')}/loki/api/v1/query_range",
        {
            "query": query,
            "start": int(start.timestamp() * 1e9),
            "end": int(end.timestamp() * 1e9),
            "limit": 500,
            "direction": "forward",
        },
    )
    if not isinstance(payload, dict):
        return 0
    written = 0
    for stream in (payload.get("data") or {}).get("result") or []:
        for stamp, line in stream.get("values") or []:
            key = f"{service}|{stamp}|{hashlib.md5(str(line).encode()).hexdigest()}"
            if key in seen:
                continue
            seen.add(key)
            try:
                ts = datetime.fromtimestamp(int(stamp) / 1e9, tz=timezone.utc)
            except (TypeError, ValueError):
                continue
            upper = str(line).upper()
            level = "ERROR" if "ERROR" in upper else (
                "WARN" if "WARN" in upper else "INFO"
            )
            row = {
                "service": service,
                "ts": ts.isoformat(),
                "level": level,
                "template": normalize_log_template(str(line)),
                "message": str(line)[:500],
                "count": 1,
            }
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    file.flush()
    return written


def _copy_changes(source: str, output: Path, start: datetime, end: datetime) -> None:
    target = output / "changes.jsonl"
    if not source:
        target.write_text("", encoding="utf-8")
        return
    path = _resolve_path(source)
    if not path.exists():
        logger.warning(f"[record] 变更文件不存在：{path}")
        target.write_text("", encoding="utf-8")
        return
    kept = 0
    with path.open("r", encoding="utf-8") as source_file, target.open(
        "w", encoding="utf-8"
    ) as target_file:
        for line in source_file:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            stamp = row.get("started_at") or row.get("ts")
            if not stamp:
                continue
            try:
                when = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            except ValueError:
                continue
            if when.tzinfo is None:
                when = when.replace(tzinfo=start.tzinfo)
            if start <= when <= end:
                target_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
    logger.info(f"[record] 变更事件写入 {kept} 条")


def main() -> int:
    args = _parse_args()
    output = _resolve_path(args.output)
    if output.exists() and any(output.iterdir()) and not args.force:
        print(
            f"[record] 输出目录非空：{output}；如需覆盖请加 --force",
            file=sys.stderr,
        )
        return 2

    query_conf = _load_yaml(_resolve_path(args.query_config))
    metric_queries = query_conf.get("metrics") or {}
    metric_units = query_conf.get("metric_units") or {}
    if not isinstance(metric_queries, dict) or not metric_queries:
        print(
            f"[record] {args.query_config} 没有 metrics 配置",
            file=sys.stderr,
        )
        return 2

    service_map: dict[str, str] = {}
    if args.service_map:
        raw_map = _load_yaml(_resolve_path(args.service_map))
        service_map = {str(key): str(value) for key, value in raw_map.items()}
    else:
        raw_map = (agent_conf.get("data_source") or {}).get("live", {}).get(
            "service_map"
        ) or {}
        if isinstance(raw_map, dict):
            service_map = {str(key): str(value) for key, value in raw_map.items()}
    reverse_map = {value: key for key, value in service_map.items()}

    loki_query_template = (
        args.loki_query_template
        or str(
            ((agent_conf.get("data_source") or {}).get("live") or {}).get(
                "loki_query_template"
            )
            or '{service_name="{{service}}"}'
        )
    )
    alert_label = args.alert_label or str(
        ((agent_conf.get("data_source") or {}).get("live") or {}).get(
            "alert_label"
        )
        or "service_name"
    )
    changes_file = args.changes_file or str(
        ((agent_conf.get("data_source") or {}).get("live") or {}).get(
            "changes_file"
        )
        or ""
    )

    if args.dry_run:
        print(f"[record] output={output}")
        print(f"[record] services={args.services}")
        print(f"[record] service_map={service_map}")
        for metric, template in metric_queries.items():
            backend = service_map.get(args.services[0], args.services[0])
            print(f"  {metric}: {str(template).replace('{{service}}', backend)}")
        print(f"[record] loki_query={loki_query_template}")
        return 0

    tz = ZoneInfo(args.timezone)
    start = datetime.now(tz)
    end = start + timedelta(seconds=args.duration)
    output.mkdir(parents=True, exist_ok=True)

    alerts_path = output / "alerts.jsonl"
    metrics_path = output / "metrics.jsonl"
    logs_path = output / "logs.jsonl"
    seen_alerts: set[str] = set()
    seen_logs: set[str] = set()
    metrics_written = 0

    client = httpx.Client(timeout=args.timeout)
    try:
        with alerts_path.open("w", encoding="utf-8") as alerts_file, \
                metrics_path.open("w", encoding="utf-8") as metrics_file, \
                logs_path.open("w", encoding="utf-8") as logs_file:
            while datetime.now(tz) < end:
                now = datetime.now(tz)
                for service in args.services:
                    backend = service_map.get(service, service)
                    for metric, template in metric_queries.items():
                        query = str(template).replace("{{service}}", backend)
                        value = _prom_instant(
                            client,
                            args.prometheus_url,
                            query,
                            now,
                        )
                        if value is None:
                            continue
                        row = {
                            "service": service,
                            "metric": metric,
                            "ts": now.isoformat(),
                            "value": value,
                            "unit": metric_units.get(metric),
                        }
                        metrics_file.write(
                            json.dumps(row, ensure_ascii=False) + "\n"
                        )
                        metrics_written += 1
                    if args.loki_url:
                        _record_logs(
                            client,
                            args.loki_url,
                            loki_query_template,
                            service,
                            backend,
                            now - timedelta(seconds=args.interval),
                            now,
                            seen_logs,
                            logs_file,
                        )
                metrics_file.flush()
                if args.alertmanager_url:
                    _record_alerts(
                        client,
                        args.alertmanager_url,
                        alert_label,
                        reverse_map,
                        seen_alerts,
                        alerts_file,
                    )
                logger.info(
                    f"[record] {now.isoformat()} metrics={metrics_written} "
                    f"alerts={len(seen_alerts)} logs={len(seen_logs)}"
                )
                time.sleep(max(1, args.interval))
    except KeyboardInterrupt:
        logger.warning("[record] 收到中断，保存已完成的数据")
    finally:
        client.close()
        recorded_end = datetime.now(tz)
        _copy_changes(changes_file, output, start, recorded_end)

        topology_source = _resolve_path(args.topology_file) if args.topology_file else None
        if topology_source and topology_source.exists():
            shutil.copyfile(topology_source, output / "topology.json")
        else:
            (output / "topology.json").write_text("{}\n", encoding="utf-8")

        meta = {
            "schema_version": 1,
            "incident_id": output.name,
            "recorded_at": recorded_end.isoformat(),
            "window_start": start.isoformat(),
            "window_end": recorded_end.isoformat(),
            "timezone": args.timezone,
            "services": args.services,
            "service_map": service_map,
            "metric_units": metric_units,
            "sources": {
                "prometheus": args.prometheus_url,
                "alertmanager": args.alertmanager_url,
                "loki": args.loki_url,
                "changes_file": changes_file,
                "topology_file": str(topology_source or ""),
            },
            "counts": {
                "metrics": metrics_written,
                "alerts": len(seen_alerts),
                "logs": len(seen_logs),
            },
        }
        (output / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(f"[record] 录制完成：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
