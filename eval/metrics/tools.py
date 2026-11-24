"""工具调用指标：工具选择、参数正确性。"""

from __future__ import annotations

from typing import Any

from eval.schemas import ToolCallRecord


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def tool_metrics(
    expected_tools: list[str],
    required_args: dict[str, dict[str, Any]],
    actual_calls: list[ToolCallRecord],
) -> dict[str, Any]:
    expected = set(expected_tools)
    actual_names = [call.name for call in actual_calls]
    actual_set = set(actual_names)
    matched = expected & actual_set

    recall = len(matched) / len(expected) if expected else 1.0
    precision = (
        len(matched) / len(actual_set)
        if actual_set
        else (1.0 if not expected else 0.0)
    )
    exact = expected == actual_set

    arg_checks: list[dict[str, Any]] = []
    for tool_name, expected_args in required_args.items():
        calls = [call for call in actual_calls if call.name == tool_name]
        if not calls:
            arg_checks.append(
                {
                    "tool": tool_name,
                    "matched": False,
                    "reason": "tool_not_called",
                    "expected": expected_args,
                }
            )
            continue

        matched_call = next(
            (
                call
                for call in calls
                if all(
                    _norm(call.args.get(key)) == _norm(value)
                    for key, value in expected_args.items()
                )
            ),
            None,
        )
        arg_checks.append(
            {
                "tool": tool_name,
                "matched": matched_call is not None,
                "expected": expected_args,
                "actual": [call.args for call in calls],
            }
        )

    arg_accuracy = (
        sum(1 for check in arg_checks if check["matched"]) / len(arg_checks)
        if arg_checks
        else 1.0
    )

    return {
        "tool_recall": recall,
        "tool_precision": precision,
        "tool_exact_set": exact,
        "arg_accuracy": arg_accuracy,
        "expected_tools": sorted(expected),
        "actual_tools": actual_names,
        "missing_tools": sorted(expected - actual_set),
        "extra_tools": [name for name in actual_names if name not in expected],
        "arg_checks": arg_checks,
    }
