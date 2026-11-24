"""Router 槽位、动作与路由通过率指标。

槽位指标只评估 expected_slots 中出现的 key；额外抽取的槽位不惩罚
（例如追问场景只要求 service_name，模型额外抽到 time_range 是合理的）。
"""

from __future__ import annotations

from typing import Any

from eval.schemas import CaseResult, EvalCase


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def slot_metrics(
    expected_slots: dict[str, Any],
    predicted_slots: dict[str, Any],
) -> dict[str, Any]:
    expected = {
        key: value
        for key, value in (expected_slots or {}).items()
        if value not in (None, "")
    }
    predicted = {
        key: value
        for key, value in (predicted_slots or {}).items()
        if value not in (None, "")
    }

    if not expected:
        return {
            "slot_accuracy": None,
            "slot_matches": [],
            "slot_mismatches": [],
            "slot_extra": sorted(set(predicted) - set(expected)),
        }

    matches: list[str] = []
    mismatches: list[str] = []
    for key, expected_value in expected.items():
        if key in predicted and _norm(predicted[key]) == _norm(expected_value):
            matches.append(key)
        else:
            mismatches.append(key)

    return {
        "slot_accuracy": len(matches) / len(expected),
        "slot_matches": matches,
        "slot_mismatches": mismatches,
        "slot_extra": sorted(set(predicted) - set(expected)),
    }


def expected_action_for(case: EvalCase) -> str:
    if case.expected_action:
        return case.expected_action
    if case.expected_intent == "clarification":
        return "clarify"
    if case.expected_intent == "out_of_scope":
        return "refuse"
    return "answer"


def action_metrics(case: EvalCase, result: CaseResult) -> dict[str, Any]:
    expected = expected_action_for(case)
    predicted = result.predicted_action
    expected_missing = set(case.expected_missing_slots or [])
    predicted_missing = set(result.predicted_missing_slots or [])
    no_tools = len(result.tool_calls) == 0

    return {
        "expected_action": expected,
        "action_correct": None if predicted is None else predicted == expected,
        "missing_slot_correct": (
            None
            if not expected_missing
            else expected_missing == predicted_missing
        ),
        "no_tools": no_tools,
        "clarification_triggered": predicted == "clarify",
        "clarification_correct": (
            None if expected != "clarify" else predicted == "clarify" and no_tools
        ),
        "refusal_correct": (
            None if expected != "refuse" else predicted == "refuse" and no_tools
        ),
    }


def router_metrics(case: EvalCase, result: CaseResult) -> dict[str, Any]:
    """计算 router_passed；legacy 运行（无 router 输出）返回 None。"""
    if result.intent_source != "router":
        return {
            "router_passed": None,
            "intent_proxy_correct": (
                None
                if not case.expected_intent or not result.intent_proxy
                else case.expected_intent == result.intent_proxy
            ),
        }

    intent_correct = (
        None
        if not case.expected_intent
        else case.expected_intent == result.predicted_intent
    )
    slot = slot_metrics(case.expected_slots, result.predicted_slots)
    action = action_metrics(case, result)

    checks: list[bool] = []
    if intent_correct is not None:
        checks.append(intent_correct)
    if slot["slot_accuracy"] is not None:
        checks.append(slot["slot_accuracy"] == 1.0)
    if action["action_correct"] is not None:
        checks.append(bool(action["action_correct"]))
    if case.expected_missing_slots:
        checks.append(bool(action["missing_slot_correct"]))
    expected = action["expected_action"]
    if expected in ("clarify", "refuse"):
        checks.append(bool(action["no_tools"]))

    return {
        "router_passed": all(checks) if checks else None,
        "intent_correct": intent_correct,
        "intent_proxy_correct": (
            None
            if not case.expected_intent or not result.intent_proxy
            else case.expected_intent == result.intent_proxy
        ),
        **slot,
        **action,
    }
