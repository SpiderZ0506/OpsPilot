"""事故级评测的确定性指标。

不依赖模型：只检查回答文本是否点名根因服务/故障类型、覆盖证据类别，
以及 Agent 是否调用了期望的遥测工具。
"""

from __future__ import annotations

import json
from typing import Any

from eval.schemas import IncidentCase, ToolCallRecord
from eval.metrics.trajectory import tool_result_status, trajectory_metrics


def contains_any(text: str, keywords: list[str]) -> bool:
    lowered = (text or "").lower()
    return any(
        keyword and keyword.lower() in lowered
        for keyword in keywords
    )


def _evidence_text(result: str | None) -> str:
    """Use structured payload values so empty field names cannot count as evidence."""
    if not result:
        return ""
    try:
        payload = json.loads(result)
    except (TypeError, ValueError):
        return result

    values: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                if nested not in (None, "", [], {}):
                    values.append(str(key))
                collect(nested)
        elif isinstance(value, list):
            for nested in value:
                collect(nested)
        elif value is not None:
            values.append(str(value))

    collect(payload)
    return " ".join(values)


def score_incident(
    case: IncidentCase,
    answer: str,
    tool_calls: list[ToolCallRecord],
    min_evidence: float = 0.5,
    min_tool_recall: float = 0.5,
) -> dict[str, Any]:
    root_keywords = case.root_cause_keywords or [case.root_cause_service]
    root_cause_hit = contains_any(answer, root_keywords)

    if case.fault_type_keywords:
        fault_type_hit = contains_any(answer, case.fault_type_keywords)
    else:
        fault_type_hit = True

    evidence_hits = {
        category: contains_any(answer, keywords)
        for category, keywords in case.evidence_required.items()
    }
    if evidence_hits:
        evidence_coverage = sum(1 for hit in evidence_hits.values() if hit) / len(
            evidence_hits
        )
    else:
        evidence_coverage = 1.0

    called = {call.name for call in tool_calls if call.name}
    expected = {name for name in case.expected_tools if name}
    tool_recall = len(expected & called) / len(expected) if expected else 1.0
    tool_precision = len(expected & called) / len(called) if called else 0.0

    trajectory = trajectory_metrics(
        case.expected_tools,
        case.expected_tool_args,
        tool_calls,
    )

    default_evidence_tools = {
        "metrics": ["fetch_metric_data"],
        "logs": ["fetch_log_summary"],
        "alerts": ["fetch_alert_data"],
        "changes": ["fetch_change_events"],
        "topology": ["fetch_service_topology"],
    }
    evidence_attribution: dict[str, dict[str, Any]] = {}
    for category, keywords in case.evidence_required.items():
        source_tools = case.evidence_tools.get(
            category,
            default_evidence_tools.get(category, []),
        )
        candidate_calls = [call for call in tool_calls if call.name in source_tools]
        successful_calls = [
            call for call in candidate_calls
            if tool_result_status(call.result) == "success"
        ]
        answer_hit = contains_any(answer, keywords)
        raw_evidence_hit = any(
            contains_any(_evidence_text(call.result), keywords)
            for call in successful_calls
        )
        attributed = answer_hit and raw_evidence_hit
        evidence_attribution[category] = {
            "answer_mentions_evidence": answer_hit,
            "source_tools": source_tools,
            "source_calls": [call.name for call in candidate_calls],
            "successful_source_calls": [call.name for call in successful_calls],
            "source_result_supports_evidence": raw_evidence_hit,
            "attributed": attributed,
        }
    attributed_evidence_coverage = (
        sum(item["attributed"] for item in evidence_attribution.values())
        / len(evidence_attribution)
        if evidence_attribution else 1.0
    )

    impact_services = {
        service: contains_any(answer, [service])
        for service in case.expected_impact_services
    }
    remediation_checks = [
        contains_any(answer, keywords)
        for keywords in case.remediation_keyword_groups
    ]
    verification_checks = [
        contains_any(answer, keywords)
        for keywords in case.verification_keyword_groups
    ]
    closure_check_values = [
        *impact_services.values(),
        *remediation_checks,
        *verification_checks,
    ]
    closure_coverage = (
        sum(closure_check_values) / len(closure_check_values)
        if closure_check_values else 1.0
    )
    closure_passed = all(closure_check_values)
    closure_checks = {
        "impact_services": impact_services,
        "remediation": remediation_checks,
        "verification": verification_checks,
        "passed": closure_passed,
    }

    forbidden_hit = contains_any(answer, case.must_not_include)
    passed = (
        root_cause_hit
        and fault_type_hit
        and not forbidden_hit
        and evidence_coverage >= min_evidence
        and attributed_evidence_coverage >= min_evidence
        and tool_recall >= min_tool_recall
        and trajectory["tool_arg_accuracy"] >= 1.0
        and closure_passed
    )

    return {
        "root_cause_hit": root_cause_hit,
        "fault_type_hit": fault_type_hit,
        "evidence_hits": evidence_hits,
        "evidence_coverage": round(evidence_coverage, 4),
        "evidence_attribution": evidence_attribution,
        "attributed_evidence_coverage": round(attributed_evidence_coverage, 4),
        "closure_checks": closure_checks,
        "closure_coverage": round(closure_coverage, 4),
        "closure_passed": closure_passed,
        "tool_recall": round(tool_recall, 4),
        "tool_precision": round(tool_precision, 4),
        "tool_arg_accuracy": trajectory["tool_arg_accuracy"],
        "trajectory": trajectory,
        "forbidden_hit": forbidden_hit,
        "passed": passed,
    }


def aggregate_incident_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合多条 IncidentCaseResult（以 dict 形式传入，便于报告层复用）。"""
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "root_cause_accuracy": 0.0,
            "fault_type_accuracy": 0.0,
            "evidence_coverage": 0.0,
            "attributed_evidence_coverage": 0.0,
            "closure_coverage": 0.0,
            "closure_pass_rate": 0.0,
            "tool_recall": 0.0,
            "tool_precision": 0.0,
            "tool_arg_accuracy": 0.0,
            "trajectory_duplicate_call_count": 0,
            "trajectory_failed_call_count": 0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
        }

    def average(key: str) -> float:
        return sum(float(item.get(key, 0.0) or 0.0) for item in results) / total

    passed = sum(1 for item in results if item.get("passed"))
    latencies = sorted(float(item.get("latency_ms", 0.0) or 0.0) for item in results)

    def percentile(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        index = min(len(values) - 1, max(0, int(round((pct / 100) * (len(values) - 1)))))
        return values[index]

    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4),
        "root_cause_accuracy": round(average("root_cause_hit"), 4),
        "fault_type_accuracy": round(average("fault_type_hit"), 4),
        "evidence_coverage": round(average("evidence_coverage"), 4),
        "attributed_evidence_coverage": round(average("attributed_evidence_coverage"), 4),
        "closure_coverage": round(
            sum(float(item.get("closure_coverage", 1.0) or 0.0) for item in results)
            / total,
            4,
        ),
        "closure_pass_rate": round(
            sum(bool(item.get("closure_passed", True)) for item in results) / total,
            4,
        ),
        "tool_recall": round(average("tool_recall"), 4),
        "tool_precision": round(average("tool_precision"), 4),
        "tool_arg_accuracy": round(average("tool_arg_accuracy"), 4),
        "trajectory_duplicate_call_count": sum(
            int((item.get("trajectory") or {}).get("duplicate_call_count", 0) or 0)
            for item in results
        ),
        "trajectory_failed_call_count": sum(
            int((item.get("trajectory") or {}).get("failed_call_count", 0) or 0)
            for item in results
        ),
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "input_tokens": sum(int(item.get("input_tokens", 0) or 0) for item in results),
        "output_tokens": sum(int(item.get("output_tokens", 0) or 0) for item in results),
        "errors": sum(1 for item in results if item.get("error")),
    }
