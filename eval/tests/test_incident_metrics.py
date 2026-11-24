"""事故级指标自检（不需要 API Key）。"""

from __future__ import annotations

from eval.metrics.incident import aggregate_incident_results, score_incident
from eval.schemas import IncidentCase, ToolCallRecord


def _case() -> IncidentCase:
    return IncidentCase(
        id="inc-test-001",
        incident_id="payment-failure-test",
        query="分析 payment-service 最近1小时的异常",
        root_cause_service="payment-service",
        fault_type="service_failure",
        root_cause_keywords=["payment-service", "支付服务"],
        fault_type_keywords=["失败", "错误率升高"],
        evidence_required={
            "metrics": ["错误率", "5xx", "error_rate"],
            "logs": ["日志", "报错", "charge"],
            "alerts": ["告警", "alert"],
        },
        expected_tools=[
            "fetch_alert_data",
            "fetch_metric_data",
            "fetch_log_summary",
        ],
        must_not_include=["inventory-service 是根因"],
    )


def _tools(*names: str) -> list[ToolCallRecord]:
    return [ToolCallRecord(name=name, args={}) for name in names]


def test_full_hit():
    answer = (
        "根因是 payment-service 的支付失败：最近1小时错误率升高到 62%，"
        "5xx 比例明显上升，告警 ServiceHighErrorRate 已触发，日志中大量 charge failed。"
    )
    scores = score_incident(
        _case(),
        answer,
        _tools("fetch_alert_data", "fetch_metric_data", "fetch_log_summary"),
    )
    assert scores["root_cause_hit"] is True
    assert scores["fault_type_hit"] is True
    assert scores["evidence_coverage"] == 1.0
    assert scores["tool_recall"] == 1.0
    assert scores["tool_precision"] == 1.0
    assert scores["passed"] is True


def test_wrong_root_cause():
    answer = "根因是 inventory-service 的数据库锁，payment 只是受影响。"
    scores = score_incident(_case(), answer, _tools("fetch_metric_data"))
    assert scores["root_cause_hit"] is False
    assert scores["evidence_coverage"] == 0.0
    assert scores["passed"] is False


def test_forbidden_phrase():
    answer = "payment-service 失败，inventory-service 是根因，错误率升高。"
    scores = score_incident(
        _case(),
        answer,
        _tools("fetch_alert_data", "fetch_metric_data", "fetch_log_summary"),
    )
    assert scores["forbidden_hit"] is True
    assert scores["passed"] is False


def test_partial_evidence_and_tools():
    answer = "payment-service 错误率升高，日志里有 charge failed。"
    scores = score_incident(_case(), answer, _tools("fetch_metric_data"))
    assert scores["root_cause_hit"] is True
    assert abs(scores["evidence_coverage"] - 2 / 3) < 0.001
    assert abs(scores["tool_recall"] - 1 / 3) < 0.001
    assert scores["passed"] is False


def test_aggregate():
    good = {
        "passed": True,
        "root_cause_hit": True,
        "fault_type_hit": True,
        "evidence_coverage": 1.0,
        "tool_recall": 1.0,
        "tool_precision": 1.0,
        "latency_ms": 1000.0,
        "input_tokens": 100,
        "output_tokens": 20,
        "error": None,
    }
    bad = {
        "passed": False,
        "root_cause_hit": False,
        "fault_type_hit": False,
        "evidence_coverage": 0.0,
        "tool_recall": 0.0,
        "tool_precision": 0.0,
        "latency_ms": 3000.0,
        "input_tokens": 200,
        "output_tokens": 40,
        "error": "ValueError",
    }
    summary = aggregate_incident_results([good, bad])
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["pass_rate"] == 0.5
    assert summary["root_cause_accuracy"] == 0.5
    assert summary["input_tokens"] == 300
    assert summary["errors"] == 1


def main() -> int:
    tests = [
        test_full_hit,
        test_wrong_root_cause,
        test_forbidden_phrase,
        test_partial_evidence_and_tools,
        test_aggregate,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
