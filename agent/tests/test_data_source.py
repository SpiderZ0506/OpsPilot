"""遥测数据源自检：时间窗、replay 聚合、fixture 兜底。

不连接 Prometheus/Loki，不需要 API Key。

运行：
    python -m agent.tests.test_data_source
"""

from __future__ import annotations

import copy
import json
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from agent.tools.sources.fixture import FixtureProvider
from agent.tools.sources.live import normalize_log_template
from agent.tools.sources.replay import ReplayProvider
from agent.tools.telemetry import normalize_service_name, resolve_time_window


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_incident(root: Path) -> Path:
    incident = root / "order-pool-20261123"
    incident.mkdir(parents=True)
    meta = {
        "schema_version": 1,
        "incident_id": "order-pool-20261123",
        "recorded_at": "2026-11-23T15:00:00+08:00",
        "window_start": "2026-11-23T14:00:00+08:00",
        "window_end": "2026-11-23T15:00:00+08:00",
        "timezone": "Asia/Shanghai",
        "metric_units": {"cpu_usage": "%", "error_rate": "%"},
        "services": ["order-service"],
        "service_map": {"order-service": "checkoutservice"},
    }
    (incident / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metrics = []
    for index, value in enumerate([60, 70, 82, 90, 95]):
        metrics.append(
            {
                "service": "order-service",
                "metric": "cpu_usage",
                "ts": f"2026-11-23T14:{index * 10 + 5:02d}:00+08:00",
                "value": value,
            }
        )
        metrics.append(
            {
                "service": "order-service",
                "metric": "error_rate",
                "ts": f"2026-11-23T14:{index * 10 + 5:02d}:00+08:00",
                "value": value / 10,
            }
        )
    _write_jsonl(incident / "metrics.jsonl", metrics)

    _write_jsonl(
        incident / "alerts.jsonl",
        [
            {
                "service": "order-service",
                "name": "HighErrorRate",
                "severity": "critical",
                "description": "5xx 错误率超过 5%",
                "starts_at": "2026-11-23T14:10:00+08:00",
                "status": "active",
            },
            {
                "service": "order-service",
                "name": "HighLatency",
                "severity": "warning",
                "description": "P99 超过 1s",
                "starts_at": "2026-11-23T14:20:00+08:00",
                "ends_at": "2026-11-23T14:40:00+08:00",
                "status": "resolved",
            },
            {
                "service": "order-service",
                "name": "OldAlert",
                "severity": "warning",
                "description": "早上遗留的告警",
                "starts_at": "2026-11-23T09:00:00+08:00",
                "ends_at": "2026-11-23T09:30:00+08:00",
                "status": "resolved",
            },
        ],
    )

    _write_jsonl(
        incident / "logs.jsonl",
        [
            {
                "service": "order-service",
                "ts": "2026-11-23T14:12:00+08:00",
                "level": "ERROR",
                "template": "SQLTransientConnectionException: Connection is not available",
                "count": 3,
            },
            {
                "service": "order-service",
                "ts": "2026-11-23T14:15:00+08:00",
                "level": "ERROR",
                "template": "Timeout while calling inventory-service",
                "count": 2,
            },
        ],
    )

    _write_jsonl(
        incident / "changes.jsonl",
        [
            {
                "service": "order-service",
                "change_id": "CHG-001",
                "type": "deployment",
                "started_at": "2026-11-23T14:05:00+08:00",
                "summary": "maxPoolSize 50 -> 20",
            },
            {
                "service": "order-service",
                "change_id": "CHG-000",
                "type": "config",
                "started_at": "2026-11-23T09:00:00+08:00",
                "summary": "历史变更",
            },
        ],
    )

    (incident / "topology.json").write_text(
        json.dumps(
            {
                "order-service": {
                    "upstream": ["gateway-service"],
                    "downstream": ["inventory-service"],
                    "middleware": ["MySQL"],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return incident


def test_time_window() -> None:
    now = datetime(2026, 11, 23, 15, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    start, end = resolve_time_window("今天", now, "Asia/Shanghai")
    assert start.astimezone(ZoneInfo("Asia/Shanghai")).hour == 0
    assert (end - start).total_seconds() >= 15 * 3600

    start, end = resolve_time_window("最近1小时", now, "Asia/Shanghai")
    assert (end - start).total_seconds() == 3600


def test_service_alias() -> None:
    assert normalize_service_name("订单服务") == "order-service"
    assert normalize_service_name("Order_Service") == "order-service"


def test_replay_provider() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        _build_incident(Path(temp_dir))
        provider = ReplayProvider(temp_dir)
        assert provider.available

        metrics = provider.get_metrics("订单服务", "最近1小时")
        assert metrics is not None
        assert metrics["service"] == "order-service"
        cpu = metrics["metrics"]["cpu_usage"]
        assert cpu["current"] == 95
        assert cpu["min"] == 60
        assert cpu["max"] == 95
        assert cpu["unit"] == "%"

        alerts = provider.get_alerts("order-service", "最近1小时")
        assert alerts is not None
        assert alerts["critical"] == 1
        assert alerts["warning"] == 1
        assert alerts["total"] == 2

        today_alerts = provider.get_alerts("order-service", "今天")
        assert today_alerts["total"] == 3

        logs = provider.get_logs("order-service", "最近1小时")
        assert logs is not None
        assert logs["error_count"] == 5
        assert logs["top_errors"][0]["count"] == 3

        changes = provider.get_changes("order-service", "最近1小时")
        assert changes is not None and len(changes) == 1
        assert changes[0]["change_id"] == "CHG-001"
        assert "service" in changes[0]

        topology = provider.get_topology("order-service")
        assert topology is not None
        assert topology["middleware"] == ["MySQL"]

        assert provider.get_metrics("user-service", "最近1小时") is None
        assert provider.get_alerts("order-service", "不存在的时间范围") is None


def test_checkout_contract_incident_replay() -> None:
    from eval.harness.tests.checkout import CHECKOUT_INCIDENT, checkout_dir

    provider = ReplayProvider(checkout_dir(), incident_id=CHECKOUT_INCIDENT)
    assert provider.available
    assert provider.services == (
        "gateway-service", "inventory-service", "order-service", "payment-service",
    )

    payment_metrics = provider.get_metrics("payment-service", "最近1小时")
    assert payment_metrics["metrics"]["error_rate"]["max"] == 42.0
    assert payment_metrics["metrics"]["error_rate"]["current"] == 0.3
    assert payment_metrics["metrics"]["rt"]["current"] == 120.0

    payment_alerts = provider.get_alerts("payment-service", "最近1小时")
    assert payment_alerts["alerts"][0]["status"] == "resolved"
    changes = provider.get_changes("payment-service", "最近1小时")
    assert [item["change_id"] for item in changes] == ["CHG-PAY-3920", "CHG-PAY-3921"]
    topology = provider.get_topology("order-service")
    assert topology["downstream"] == ["payment-service", "inventory-service"]
    control = provider.get_metrics("inventory-service", "最近1小时")
    assert control["metrics"]["error_rate"]["max"] == 0.2


def test_fixture_provider() -> None:
    provider = FixtureProvider(
        alert_data={"order-service": {"最近1小时": {"critical": 1, "alerts": ["x"]}}},
        metric_data={"order-service": {"最近1小时": {"cpu_usage": "83%"}}},
        log_data={"order-service": {"最近1小时": {"top_errors": ["x"]}}},
        topology_data={"order-service": {"downstream": ["payment-service"]}},
        change_data={"order-service": {"最近1小时": [{"change_id": "x"}]}},
    )
    assert provider.get_metrics("订单服务", "最近1小时")["cpu_usage"] == "83%"
    assert provider.get_topology("order-service")["downstream"] == ["payment-service"]
    assert provider.get_changes("order-service", "最近1小时")[0]["change_id"] == "x"


def test_factory_auto_replay_and_fixture() -> None:
    from agent.tools.data_source import build_data_source
    from utils.config_handler import agent_conf

    original = copy.deepcopy(agent_conf.get("data_source"))
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            _build_incident(Path(temp_dir))
            agent_conf["data_source"] = {
                "mode": "auto",
                "replay_dir": temp_dir,
                "timezone": "Asia/Shanghai",
            }
            provider = build_data_source(fixture_data={})
            assert isinstance(provider, ReplayProvider)

            empty = Path(temp_dir) / "empty"
            empty.mkdir()
            agent_conf["data_source"]["replay_dir"] = str(empty)
            fallback = build_data_source(
                fixture_data={
                    "metrics": {
                        "order-service": {
                            "最近1小时": {"cpu_usage": "1%"}
                        }
                    }
                }
            )
            assert isinstance(fallback, FixtureProvider)
            assert fallback.get_metrics("order-service", "最近1小时")
    finally:
        if original is None:
            agent_conf.pop("data_source", None)
        else:
            agent_conf["data_source"] = original


def test_log_template() -> None:
    line = "2026-11-23 14:12:00 ERROR request 12345 to 10.0.0.1 took 300ms"
    template = normalize_log_template(line)
    assert "<n>" in template
    assert "<ip>" in template
    assert "300ms" not in template


def main() -> None:
    test_time_window()
    test_service_alias()
    test_replay_provider()
    test_checkout_contract_incident_replay()
    test_fixture_provider()
    test_factory_auto_replay_and_fixture()
    test_log_template()
    print("[agent.tests.test_data_source] 7 项自检通过")


if __name__ == "__main__":
    main()
