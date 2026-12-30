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
        expected_tool_args={
            "fetch_alert_data": {"service_name": "payment-service", "time_range": "最近1小时"},
            "fetch_metric_data": {"service_name": "payment-service", "time_range": "最近1小时"},
            "fetch_log_summary": {"service_name": "payment-service", "time_range": "最近1小时"},
        },
        must_not_include=["inventory-service 是根因"],
    )


def _tools(*items: tuple[str, dict, str | None]) -> list[ToolCallRecord]:
    return [ToolCallRecord(name=name, args=args, result=result) for name, args, result in items]


def _args() -> dict[str, str]:
    return {"service_name": "payment-service", "time_range": "最近1小时"}


def test_full_hit_with_attributed_evidence():
    answer = "根因是 payment-service 的支付失败：错误率升高，告警已触发，日志有 charge failed。"
    args = _args()
    calls = _tools(
        ("fetch_alert_data", args, '{"alerts":["ServiceHighErrorRate alert"]}'),
        ("fetch_metric_data", args, '{"error_rate":0.62,"5xx":0.4}'),
        ("fetch_log_summary", args, '{"top_errors":["charge failed"]}'),
    )
    scores = score_incident(_case(), answer, calls)
    assert scores["evidence_coverage"] == 1.0
    assert scores["attributed_evidence_coverage"] == 1.0
    assert scores["tool_arg_accuracy"] == 1.0
    assert scores["passed"] is True


def test_answer_keyword_without_source_is_not_attributed():
    args = _args()
    calls = _tools(
        ("fetch_alert_data", args, '{"alerts":[]}'),
        ("fetch_metric_data", args, '{"qps":10}'),
        ("fetch_log_summary", args, '{"message":"no matching data"}'),
    )
    scores = score_incident(
        _case(),
        "payment-service 失败，错误率升高，告警已触发，日志中有 charge failed。",
        calls,
    )
    assert scores["evidence_coverage"] == 1.0
    assert scores["attributed_evidence_coverage"] == 0.0
    assert scores["passed"] is False


def test_wrong_root_cause():
    scores = score_incident(
        _case(),
        "根因是 inventory-service 的数据库锁，payment 只是受影响。",
        _tools(("fetch_metric_data", {}, '{"error_rate":0.2}')),
    )
    assert scores["root_cause_hit"] is False
    assert scores["evidence_coverage"] == 0.0
    assert scores["passed"] is False


def test_forbidden_phrase():
    args = _args()
    scores = score_incident(
        _case(),
        "payment-service 失败，inventory-service 是根因，错误率升高。",
        _tools(
            ("fetch_alert_data", args, '{"alerts":["alert"]}'),
            ("fetch_metric_data", args, '{"error_rate":0.62}'),
            ("fetch_log_summary", args, '{"error":"charge failed"}'),
        ),
    )
    assert scores["forbidden_hit"] is True
    assert scores["passed"] is False


def test_partial_evidence_and_tools():
    args = _args()
    scores = score_incident(
        _case(),
        "payment-service 错误率升高，日志里有 charge failed。",
        _tools(("fetch_metric_data", args, '{"error_rate":0.62}')),
    )
    assert scores["root_cause_hit"] is True
    assert abs(scores["evidence_coverage"] - 2 / 3) < 0.001
    assert abs(scores["tool_recall"] - 1 / 3) < 0.001
    assert scores["passed"] is False


def test_wrong_args_and_duplicate_failure_are_visible():
    good = _args()
    wrong = {"service_name": "inventory-service", "time_range": "最近1小时"}
    calls = _tools(
        ("fetch_metric_data", wrong, '{"ok":false,"error":"timeout"}'),
        ("fetch_metric_data", wrong, '{"ok":false,"error":"timeout"}'),
    )
    scores = score_incident(_case(), "payment-service 失败", calls)
    assert scores["tool_arg_accuracy"] == 0.0
    assert scores["trajectory"]["duplicate_call_count"] == 1
    assert scores["trajectory"]["failed_call_count"] == 2


def test_incident_closure_requires_impact_action_and_verification():
    case = _case().model_copy(update={
        "expected_impact_services": ["gateway-service", "order-service", "payment-service"],
        "remediation_keyword_groups": [["回滚", "回退"]],
        "verification_keyword_groups": [["错误率", "error_rate"], ["告警已解除", "告警恢复"], ["恢复到基线", "恢复正常"]],
    })
    args = _args()
    calls = _tools(
        ("fetch_alert_data", args, '{"alerts":["alert"]}'),
        ("fetch_metric_data", args, '{"error_rate":0.3}'),
        ("fetch_log_summary", args, '{"top_errors":["charge failed"]}'),
    )
    answer = (
        "payment-service 回滚完成，gateway-service、order-service 与 payment-service "
        "均已恢复；error_rate 回落，相关告警已解除，错误率恢复到基线。"
    )
    passed = score_incident(case, answer, calls)
    incomplete = score_incident(case, "payment-service 回滚完成，error_rate 回落。", calls)
    assert passed["closure_passed"] is True
    assert passed["closure_coverage"] == 1.0
    assert incomplete["closure_passed"] is False
    assert incomplete["passed"] is False


def test_aggregate_includes_trajectory_dimensions():
    good = {
        "passed": True, "root_cause_hit": True, "fault_type_hit": True,
        "evidence_coverage": 1.0, "attributed_evidence_coverage": 1.0,
        "tool_recall": 1.0, "tool_precision": 1.0, "tool_arg_accuracy": 1.0,
        "trajectory": {"duplicate_call_count": 2, "failed_call_count": 1},
        "latency_ms": 1000.0, "input_tokens": 100, "output_tokens": 20,
    }
    summary = aggregate_incident_results([good])
    assert summary["attributed_evidence_coverage"] == 1.0
    assert summary["tool_arg_accuracy"] == 1.0
    assert summary["trajectory_duplicate_call_count"] == 2
    assert summary["trajectory_failed_call_count"] == 1


def main() -> int:
    tests = [
        test_full_hit_with_attributed_evidence,
        test_answer_keyword_without_source_is_not_attributed,
        test_wrong_root_cause,
        test_forbidden_phrase,
        test_partial_evidence_and_tools,
        test_wrong_args_and_duplicate_failure_are_visible,
        test_incident_closure_requires_impact_action_and_verification,
        test_aggregate_includes_trajectory_dimensions,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
