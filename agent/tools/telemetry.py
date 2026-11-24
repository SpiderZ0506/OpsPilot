"""AIOps 遥测数据协议与通用工具。

工具层只依赖 `AIOpsDataSource`；具体后端（fixture / 录制回放 / Prometheus+Loki）
负责把数据归一化成工具需要的 dict 结构。
"""

from __future__ import annotations

import math
from datetime import datetime, time, timedelta, timezone
from typing import Any, Protocol, runtime_checkable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

SERVICE_ALIASES = {
    "订单服务": "order-service",
    "order": "order-service",
    "order_service": "order-service",
    "支付服务": "payment-service",
    "payment": "payment-service",
    "payment_service": "payment-service",
    "库存服务": "inventory-service",
    "inventory": "inventory-service",
    "inventory_service": "inventory-service",
    "用户服务": "user-service",
    "user": "user-service",
    "user_service": "user-service",
    "网关服务": "gateway-service",
    "gateway": "gateway-service",
    "gateway_service": "gateway-service",
}


def normalize_service_name(name: str) -> str:
    """把中文/简写服务名归一成 order-service 这类规范名。"""
    if not name:
        return ""
    key = str(name).strip().lower().replace("_", "-")
    return SERVICE_ALIASES.get(key, key)


def parse_ts(value: Any) -> datetime:
    """解析 ISO8601 / epoch 时间，统一为 UTC aware datetime。"""
    if isinstance(value, (int, float)):
        number = float(value)
        if number > 1e12:  # 毫秒
            number /= 1000.0
        return datetime.fromtimestamp(number, tz=timezone.utc)

    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_ts(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def resolve_time_window(
    time_range: str,
    now: datetime,
    timezone_name: str = "Asia/Shanghai",
) -> tuple[datetime, datetime]:
    """把“最近1小时/今天/本周/本月”解析为 [start, end]（UTC）。

    “今天/本周/本月”按 timezone_name 的自然日计算；end 为 now。
    """
    try:
        tz = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        # Windows 未安装 tzdata 时回退到本机时区，保证时间窗仍可用
        tz = datetime.now().astimezone().tzinfo or timezone.utc
    if now.tzinfo is None:
        now = now.replace(tzinfo=tz)
    local_now = now.astimezone(tz)
    text = (time_range or "").strip()

    if text in ("最近1小时", "最近1h", "last_1h"):
        start = local_now - timedelta(hours=1)
    elif text in ("最近24小时", "最近24h", "last_24h"):
        start = local_now - timedelta(hours=24)
    elif text in ("最近7天", "最近7d", "last_7d"):
        start = local_now - timedelta(days=7)
    elif text == "今天":
        start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    elif text == "本周":
        start_date = local_now.date() - timedelta(days=local_now.weekday())
        start = datetime.combine(start_date, time.min, tzinfo=tz)
    elif text == "本月":
        start = local_now.replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        )
    else:
        raise ValueError(f"不支持的时间范围: {time_range}")

    return start.astimezone(timezone.utc), local_now.astimezone(timezone.utc)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    return ordered[lower] * (upper - position) + ordered[upper] * (
        position - lower
    )


def summarize_series(
    points: list[tuple[datetime, float]],
    unit: str | None = None,
    max_points: int = 12,
) -> dict:
    """把时间序列压缩成 Agent 可消费的摘要，避免把原始点全部塞进 prompt。"""
    ordered = sorted(points, key=lambda item: item[0])
    values = [float(value) for _, value in ordered if value is not None]
    if not values:
        return {}

    current = values[-1]
    first = values[0]
    trend = None
    if first != 0:
        trend = round((current - first) / abs(first) * 100.0, 1)

    sampled = ordered[-max_points:]
    summary = {
        "current": round(current, 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "avg": round(sum(values) / len(values), 2),
        "p95": round(percentile(values, 95) or current, 2),
        "trend_percent": trend,
        "sample_count": len(values),
        "points": [
            {"ts": format_ts(ts), "value": round(float(value), 2)}
            for ts, value in sampled
        ],
    }
    if unit:
        summary["unit"] = unit
    return summary


@runtime_checkable
class AIOpsDataSource(Protocol):
    """工具层依赖的遥测数据源接口。"""

    def get_alerts(self, service: str, time_range: str) -> dict | None:
        ...

    def get_metrics(self, service: str, time_range: str) -> dict | None:
        ...

    def get_logs(self, service: str, time_range: str) -> dict | None:
        ...

    def get_topology(self, service: str) -> dict | None:
        ...

    def get_changes(self, service: str, time_range: str) -> list[dict] | None:
        ...
