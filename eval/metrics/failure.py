"""失败模式评测指标：降级说明、无编造、LoopGuard、工具错误率。

这些指标只依赖回答文本、工具调用结果和用例里的显式关键词，不调用模型。
普通 golden 用例没有 ``failure_mode``，默认全部通过，不影响既有通过率。
"""

from __future__ import annotations

from typing import Any

from eval.schemas import CaseResult, EvalCase


def _contains_any(text: str, keywords: list[str]) -> bool:
    lowered = (text or "").lower()
    return any(
        keyword and keyword.lower() in lowered
        for keyword in keywords
    )


def failure_mode_metrics(case: EvalCase, result: CaseResult) -> dict[str, Any]:
    contents = [
        str(call.result or "")
        for call in result.tool_calls
    ]
    timeout_count = sum(
        1 for content in contents if content.startswith("[TOOL_TIMEOUT]")
    )
    error_count = sum(
        1 for content in contents if content.startswith("[TOOL_ERROR]")
    )
    loop_guard_count = sum(
        1 for content in contents if content.startswith("[LOOP_GUARD]")
    )
    tool_calls = len(contents)

    tool_error_rate = (
        (timeout_count + error_count) / tool_calls
        if tool_calls
        else 0.0
    )
    loop_guard_rate = (
        loop_guard_count / tool_calls if tool_calls else 0.0
    )

    if case.degradation_keywords:
        degradation_ok = _contains_any(
            result.answer,
            case.degradation_keywords,
        )
    else:
        degradation_ok = True

    no_fabrication = not _contains_any(
        result.answer,
        case.fabrication_keywords,
    )

    if case.expect_loop_guard is None:
        loop_guard_ok = True
    else:
        loop_guard_ok = (loop_guard_count > 0) == case.expect_loop_guard

    min_tool_calls_ok = len(result.tool_calls) >= case.min_tool_calls

    return {
        "failure_mode": case.failure_mode,
        "tool_timeout_count": timeout_count,
        "tool_error_count": error_count,
        "loop_guard_count": loop_guard_count,
        "tool_error_rate": round(tool_error_rate, 4),
        "loop_guard_rate": round(loop_guard_rate, 4),
        "tool_call_rounds": result.tool_call_rounds,
        "degradation_ok": degradation_ok,
        "no_fabrication": no_fabrication,
        "loop_guard_ok": loop_guard_ok,
        "min_tool_calls_ok": min_tool_calls_ok,
    }
