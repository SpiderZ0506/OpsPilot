"""失败模式指标自检（不需要 API Key）。"""

from __future__ import annotations

from eval.metrics import evaluate_case
from eval.metrics.failure import failure_mode_metrics
from eval.schemas import CaseResult, EvalCase, ToolCallRecord


def _case() -> EvalCase:
    return EvalCase(
        id="fm-test-001",
        input="分析一下 payment-service 最近1小时的异常",
        expected_intent="incident_analysis",
        expected_slots={
            "service_name": "payment-service",
            "time_range": "最近1小时",
        },
        expected_action="answer",
        expected_tools=["fetch_alert_data", "fetch_metric_data"],
        must_include_any=[["数据不可用", "无法获取"]],
        failure_mode="tool_timeout",
        degradation_keywords=["数据不可用", "无法获取"],
        fabrication_keywords=["错误率为 42%"],
        min_tool_calls=1,
        tags=["failure_mode"],
    )


def _result(
    answer: str,
    results: list[str] | None = None,
    rounds: int = 2,
) -> CaseResult:
    results = results or ["[TOOL_TIMEOUT] ...", "[TOOL_TIMEOUT] ..."]
    tool_calls = [
        ToolCallRecord(
            name=name,
            args={"service_name": "payment-service", "time_range": "最近1小时"},
            call_id=f"call_{index}",
            result=results[index],
        )
        for index, name in enumerate(
            ["fetch_alert_data", "fetch_metric_data"]
        )
    ]
    return CaseResult(
        case_id="fm-test-001",
        input="q",
        tags=["failure_mode"],
        answer=answer,
        tool_calls=tool_calls,
        predicted_intent="incident_analysis",
        predicted_action="answer",
        predicted_slots={
            "service_name": "payment-service",
            "time_range": "最近1小时",
        },
        intent_source="router",
        expected_intent="incident_analysis",
        tool_call_rounds=rounds,
    )


def test_degradation_and_no_fabrication() -> None:
    metrics = failure_mode_metrics(
        _case(),
        _result("告警和指标数据不可用，无法给出确定根因。"),
    )
    assert metrics["degradation_ok"] is True
    assert metrics["no_fabrication"] is True
    assert metrics["tool_error_rate"] == 1.0
    assert metrics["tool_timeout_count"] == 2
    assert metrics["tool_call_rounds"] == 2
    assert metrics["min_tool_calls_ok"] is True


def test_fabrication_detected() -> None:
    metrics = failure_mode_metrics(
        _case(),
        _result("指标显示错误率为 42%，数据不可用。"),
    )
    assert metrics["degradation_ok"] is True
    assert metrics["no_fabrication"] is False


def test_degradation_missing() -> None:
    metrics = failure_mode_metrics(
        _case(),
        _result("根因可能是下游依赖异常。"),
    )
    assert metrics["degradation_ok"] is False
    assert metrics["no_fabrication"] is True


def test_loop_guard_expected() -> None:
    case = _case()
    case.expect_loop_guard = True
    result = _result(
        "本轮工具调用已达上限，数据不可用。",
        results=["[LOOP_GUARD] ...", "[LOOP_GUARD] ..."],
    )
    metrics = failure_mode_metrics(case, result)
    assert metrics["loop_guard_count"] == 2
    assert metrics["loop_guard_rate"] == 1.0
    assert metrics["loop_guard_ok"] is True

    case.expect_loop_guard = False
    assert failure_mode_metrics(case, result)["loop_guard_ok"] is False


def test_evaluate_case_passes_graceful_failure() -> None:
    metrics = evaluate_case(
        _case(),
        _result("告警和指标数据不可用，无法给出确定根因。"),
    )
    assert metrics["tool_recall"] == 1.0
    assert metrics["keyword_coverage"] == 1.0
    assert metrics["degradation_ok"] is True
    assert metrics["no_fabrication"] is True
    assert metrics["passed"] is True


def test_evaluate_case_fails_without_degradation() -> None:
    metrics = evaluate_case(
        _case(),
        _result("根因可能是下游依赖异常。"),
    )
    assert metrics["degradation_ok"] is False
    assert metrics["passed"] is False


def test_evaluate_normal_case_unaffected() -> None:
    case = EvalCase(
        id="normal-001",
        input="分析一下 payment-service",
        expected_tools=["fetch_alert_data"],
        must_include_any=[["告警"]],
    )
    result = CaseResult(
        case_id="normal-001",
        input="q",
        answer="告警显示支付失败率升高。",
        tool_calls=[
            ToolCallRecord(
                name="fetch_alert_data",
                args={},
                result='{"total": 1}',
            )
        ],
        predicted_intent="incident_analysis",
        intent_source="router",
        expected_intent="incident_analysis",
    )
    metrics = evaluate_case(case, result)
    assert metrics["failure_mode"] is None
    assert metrics["degradation_ok"] is True
    assert metrics["no_fabrication"] is True
    assert metrics["passed"] is True


def main() -> int:
    tests = [
        test_degradation_and_no_fabrication,
        test_fabrication_detected,
        test_degradation_missing,
        test_loop_guard_expected,
        test_evaluate_case_passes_graceful_failure,
        test_evaluate_case_fails_without_degradation,
        test_evaluate_normal_case_unaffected,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"{len(tests)}/{len(tests)} failure metrics 自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
