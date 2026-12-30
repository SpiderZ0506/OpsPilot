"""Deterministic quality metrics over the tool-call trajectory."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from eval.schemas import ToolCallRecord


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def tool_result_status(result: str | None) -> str:
    if result is None:
        return "missing"
    text = result.strip()
    if not text:
        return "empty"
    for marker, status in (
        ("[TOOL_TIMEOUT]", "timeout"),
        ("[TOOL_ERROR]", "error"),
        ("[LOOP_GUARD]", "blocked"),
    ):
        if text.startswith(marker):
            return status
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return "success"
    if isinstance(payload, dict) and payload.get("ok") is False:
        return "error"
    return "success"


def trajectory_metrics(
    expected_tools: list[str],
    expected_tool_args: dict[str, Any],
    actual_calls: list[ToolCallRecord],
) -> dict[str, Any]:
    """Score tool coverage, argument fidelity, retries and execution outcomes."""
    expected = set(expected_tools)
    actual_names = [call.name for call in actual_calls]
    actual = set(actual_names)
    matched = expected & actual
    recall = len(matched) / len(expected) if expected else 1.0
    precision = len(matched) / len(actual) if actual else (1.0 if not expected else 0.0)

    arg_checks = []
    for tool_name, required_args in expected_tool_args.items():
        calls = [call for call in actual_calls if call.name == tool_name]
        signatures = required_args if isinstance(required_args, list) else [required_args]
        for index, expected_args in enumerate(signatures, 1):
            expected_args = expected_args if isinstance(expected_args, dict) else {}
            matched_call = next(
                (
                    call for call in calls
                    if all(
                        _norm(call.args.get(key)) == _norm(value)
                        for key, value in expected_args.items()
                    )
                ),
                None,
            )
            arg_checks.append({
                "tool": tool_name,
                "requirement": index,
                "expected": expected_args,
                "actual": [call.args for call in calls],
                "matched": matched_call is not None,
            })
    arg_accuracy = (
        sum(check["matched"] for check in arg_checks) / len(arg_checks)
        if arg_checks else 1.0
    )

    signatures = [
        (call.name, json.dumps(call.args, ensure_ascii=False, sort_keys=True))
        for call in actual_calls
    ]
    counts = Counter(signatures)
    duplicate_count = sum(count - 1 for count in counts.values())
    steps = []
    for index, call in enumerate(actual_calls, 1):
        status = tool_result_status(call.result)
        steps.append({
            "index": index,
            "tool": call.name,
            "args": call.args,
            "status": status,
            "result_chars": len(call.result or ""),
            "call_id": call.call_id,
        })

    failures = sum(
        step["status"] in {"timeout", "error", "empty", "missing", "blocked"}
        for step in steps
    )
    return {
        "expected_tools": sorted(expected),
        "actual_tools": actual_names,
        "missing_tools": sorted(expected - actual),
        "extra_tools": [name for name in actual_names if name not in expected],
        "tool_recall": round(recall, 4),
        "tool_precision": round(precision, 4),
        "tool_arg_accuracy": round(arg_accuracy, 4),
        "arg_checks": arg_checks,
        "call_count": len(actual_calls),
        "unique_call_count": len(counts),
        "duplicate_call_count": duplicate_count,
        "failed_call_count": failures,
        "trajectory_steps": steps,
    }
