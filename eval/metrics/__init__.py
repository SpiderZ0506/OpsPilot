"""指标计算入口。"""

from __future__ import annotations

from eval.metrics.answer import keyword_metrics
from eval.metrics.failure import failure_mode_metrics
from eval.metrics.intent import infer_intent_from_tools
from eval.metrics.slots import (
    action_metrics,
    expected_action_for,
    router_metrics,
    slot_metrics,
)
from eval.metrics.tools import tool_metrics
from eval.metrics.trajectory import trajectory_metrics
from eval.schemas import CaseResult, EvalCase

__all__ = [
    "evaluate_case",
    "failure_mode_metrics",
    "infer_intent_from_tools",
    "keyword_metrics",
    "tool_metrics",
    "trajectory_metrics",
    "slot_metrics",
    "action_metrics",
    "router_metrics",
    "expected_action_for",
]


def evaluate_case(case: EvalCase, result: CaseResult, judge: bool = False) -> dict:
    """计算单条用例的全部指标。"""
    tool_m = tool_metrics(case.expected_tools, case.required_tool_args, result.tool_calls)
    trajectory_m = trajectory_metrics(
        case.expected_tools,
        case.required_tool_args,
        result.tool_calls,
    )
    answer_m = keyword_metrics(
        result.answer,
        case.must_include,
        case.must_include_any,
        case.must_not_include,
    )

    intent_correct = None
    if case.expected_intent and result.predicted_intent:
        intent_correct = case.expected_intent == result.predicted_intent

    router_m = router_metrics(case, result)
    failure_m = failure_mode_metrics(case, result)
    failure_ok = (
        failure_m["degradation_ok"]
        and failure_m["no_fabrication"]
        and failure_m["loop_guard_ok"]
        and failure_m["min_tool_calls_ok"]
    )

    passed = (
        result.error is None
        and tool_m["tool_recall"] >= 1.0
        and tool_m["arg_accuracy"] >= 1.0
        and answer_m["keyword_coverage"] >= 0.5
        and not answer_m["forbidden_hit"]
        and failure_ok
    )

    metrics = {
        **tool_m,
        "trajectory": trajectory_m,
        "trajectory_call_count": trajectory_m["call_count"],
        "trajectory_duplicate_call_count": trajectory_m["duplicate_call_count"],
        "trajectory_failed_call_count": trajectory_m["failed_call_count"],
        **answer_m,
        **router_m,
        **failure_m,
        "intent_correct": intent_correct,
        "passed": passed,
    }

    if judge and case.reference_answer and result.answer:
        try:
            from eval.judge import judge_answer

            metrics["judge"] = judge_answer(case, result)
        except Exception as exc:  # noqa: BLE001 - judge 失败不应该中断整轮评测
            metrics["judge_error"] = f"{type(exc).__name__}: {exc}"

    return metrics
