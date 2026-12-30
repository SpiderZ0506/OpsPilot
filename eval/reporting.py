"""评测结果汇总与报告输出。"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.schemas import CaseResult, RagCaseResult


def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * p
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[int(index)]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _fmt_num(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _fmt_slots(slots: dict[str, Any] | None) -> str:
    if not slots:
        return "-"
    return ", ".join(f"{key}={value}" for key, value in slots.items())


def _metric_values(results: list[CaseResult], key: str) -> list[float]:
    values = []
    for result in results:
        value = result.metrics.get(key)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _judge_summary(results: list[CaseResult]) -> dict[str, Any] | None:
    judged = [
        result.metrics["judge"]
        for result in results
        if isinstance(result.metrics.get("judge"), dict)
    ]
    if not judged:
        return None

    keys = ["correctness", "faithfulness", "relevance", "completeness"]
    scores = {}
    for key in keys:
        values = [
            float(item[key])
            for item in judged
            if isinstance(item.get(key), (int, float))
        ]
        scores[key] = _avg(values)
    return {"cases": len(judged), "scores": scores}


def _failure_reasons(result: CaseResult) -> str:
    if result.error:
        return "执行异常"
    reasons = []
    if result.metrics.get("intent_correct") is False:
        reasons.append(
            f"意图不匹配(期望 {result.expected_intent}/预测 {result.predicted_intent})"
        )
    if result.metrics.get("router_passed") is False:
        reasons.append("Router 未通过")
    slot_accuracy = result.metrics.get("slot_accuracy")
    if slot_accuracy is not None and slot_accuracy < 1.0:
        reasons.append(
            "槽位不匹配: " + ", ".join(result.metrics.get("slot_mismatches", []))
        )
    if result.metrics.get("action_correct") is False:
        reasons.append("动作不匹配")
    if result.metrics.get("clarification_correct") is False:
        reasons.append("澄清行为错误")
    if result.metrics.get("missing_tools"):
        reasons.append("缺少工具: " + ", ".join(result.metrics["missing_tools"]))
    if result.metrics.get("arg_accuracy", 1.0) < 1.0:
        failed = [
            check["tool"]
            for check in result.metrics.get("arg_checks", [])
            if not check.get("matched")
        ]
        reasons.append("参数不匹配: " + ", ".join(failed))
    if result.metrics.get("missing_keywords"):
        reasons.append("缺少关键词: " + ", ".join(result.metrics["missing_keywords"]))
    if result.metrics.get("forbidden_hit"):
        reasons.append("命中禁止词: " + ", ".join(result.metrics.get("forbidden_hits", [])))
    if result.metrics.get("keyword_coverage", 0) < 0.5:
        reasons.append("答案覆盖不足")
    if result.metrics.get("degradation_ok") is False:
        reasons.append("缺少降级说明")
    if result.metrics.get("no_fabrication") is False:
        reasons.append("疑似编造")
    if result.metrics.get("loop_guard_ok") is False:
        reasons.append("LoopGuard 行为不符")
    if result.metrics.get("min_tool_calls_ok") is False:
        reasons.append("工具调用次数不足")
    return "; ".join(reasons) or "-"


def summarize_agent_results(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for result in results if result.metrics.get("passed"))
    errors = sum(1 for result in results if result.error)
    latencies = [result.latency_ms for result in results if result.latency_ms > 0]

    intent_router_values = [
        result.metrics["intent_correct"]
        for result in results
        if result.intent_source == "router"
        and result.metrics.get("intent_correct") is not None
    ]
    intent_proxy_values = [
        result.metrics["intent_proxy_correct"]
        for result in results
        if result.metrics.get("intent_proxy_correct") is not None
    ]
    router_values = [
        result.metrics["router_passed"]
        for result in results
        if result.metrics.get("router_passed") is not None
    ]
    clarification_values = [
        result.metrics["clarification_correct"]
        for result in results
        if result.metrics.get("clarification_correct") is not None
    ]
    confidence_values = [
        result.router_confidence
        for result in results
        if result.router_confidence is not None
    ]

    tag_groups: dict[str, list[CaseResult]] = defaultdict(list)
    for result in results:
        for tag in result.tags or ["untagged"]:
            tag_groups[tag].append(result)

    def _group_bool_rate(group: list[CaseResult], key: str) -> float | None:
        values = [
            item.metrics[key]
            for item in group
            if item.metrics.get(key) is not None
        ]
        return sum(1 for value in values if value) / len(values) if values else None

    by_tag = []
    for tag, group in sorted(tag_groups.items()):
        by_tag.append(
            {
                "tag": tag,
                "cases": len(group),
                "pass_rate": sum(1 for item in group if item.metrics.get("passed"))
                / len(group),
                "router_pass_rate": _group_bool_rate(group, "router_passed"),
                "slot_accuracy": _avg(_metric_values(group, "slot_accuracy")),
                "tool_recall": _avg(_metric_values(group, "tool_recall")),
                "keyword_coverage": _avg(_metric_values(group, "keyword_coverage")),
                "tool_precision": _avg(_metric_values(group, "tool_precision")),
            }
        )

    failure_results = [
        result
        for result in results
        if result.metrics.get("failure_mode")
    ]
    failure_mode_cases = len(failure_results)
    total_tool_calls = sum(len(result.tool_calls) for result in results)
    total_tool_errors = sum(
        int(result.metrics.get("tool_timeout_count", 0) or 0)
        + int(result.metrics.get("tool_error_count", 0) or 0)
        for result in results
    )
    total_loop_guards = sum(
        int(result.metrics.get("loop_guard_count", 0) or 0)
        for result in results
    )
    total_duplicate_calls = sum(
        int(result.metrics.get("trajectory_duplicate_call_count", 0) or 0)
        for result in results
    )
    total_failed_calls = sum(
        int(result.metrics.get("trajectory_failed_call_count", 0) or 0)
        for result in results
    )

    return {
        "cases": total,
        "passed": passed,
        "pass_rate": passed / total if total else 0.0,
        "errors": errors,
        "failure_mode_cases": failure_mode_cases,
        "degradation_rate": (
            _group_bool_rate(failure_results, "degradation_ok")
            if failure_results
            else None
        ),
        "no_fabrication_rate": (
            _group_bool_rate(failure_results, "no_fabrication")
            if failure_results
            else None
        ),
        "tool_error_rate": (
            total_tool_errors / total_tool_calls
            if total_tool_calls
            else 0.0
        ),
        "loop_guard_rate": (
            total_loop_guards / total_tool_calls
            if total_tool_calls
            else 0.0
        ),
        "trajectory_duplicate_call_count": total_duplicate_calls,
        "trajectory_failed_call_count": total_failed_calls,
        "tool_call_rounds_avg": _avg(
            _metric_values(results, "tool_call_rounds")
        ),
        "intent_accuracy": (
            sum(1 for value in intent_router_values if value)
            / len(intent_router_values)
            if intent_router_values
            else None
        ),
        "intent_accuracy_proxy": (
            sum(1 for value in intent_proxy_values if value)
            / len(intent_proxy_values)
            if intent_proxy_values
            else None
        ),
        "router_pass_rate": (
            sum(1 for value in router_values if value) / len(router_values)
            if router_values
            else None
        ),
        "router_cases": len(router_values),
        "router_passed_cases": sum(1 for value in router_values if value),
        "router_missing_cases": sum(
            1 for result in results if result.metrics.get("router_passed") is None
        ),
        "slot_accuracy": _avg(_metric_values(results, "slot_accuracy")),
        "action_accuracy": _avg(_metric_values(results, "action_correct")),
        "clarification_accuracy": (
            sum(1 for value in clarification_values if value)
            / len(clarification_values)
            if clarification_values
            else None
        ),
        "route_confidence_avg": _avg(confidence_values),
        "tool_recall": _avg(_metric_values(results, "tool_recall")),
        "tool_precision": _avg(_metric_values(results, "tool_precision")),
        "arg_accuracy": _avg(_metric_values(results, "arg_accuracy")),
        "keyword_coverage": _avg(_metric_values(results, "keyword_coverage")),
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "input_tokens": sum(result.input_tokens for result in results),
        "output_tokens": sum(result.output_tokens for result in results),
        "by_tag": by_tag,
        "judge": _judge_summary(results),
    }


def render_agent_markdown(
    summary: dict[str, Any],
    results: list[CaseResult],
    metadata: dict[str, Any],
) -> str:
    lines = [
        "# Agent 评测报告",
        "",
        "## 运行信息",
        "",
    ]
    for key, value in metadata.items():
        lines.append(f"- **{key}**: {value}")

    lines += [
        "",
        "## 汇总指标",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 用例数 | {summary['cases']} |",
        f"| 通过率 | {_fmt_pct(summary['pass_rate'])} ({summary['passed']}/{summary['cases']}) |",
        f"| Router 通过率 | {_fmt_pct(summary['router_pass_rate'])} "
        f"({summary['router_passed_cases']}/{summary['router_cases']}) |",
        f"| 意图准确率（Router） | {_fmt_pct(summary['intent_accuracy'])} |",
        f"| 意图准确率（工具代理） | {_fmt_pct(summary['intent_accuracy_proxy'])} |",
        f"| 槽位准确率 | {_fmt_pct(summary['slot_accuracy'])} |",
        f"| 动作准确率 | {_fmt_pct(summary['action_accuracy'])} |",
        f"| 澄清准确率 | {_fmt_pct(summary['clarification_accuracy'])} |",
        f"| Router 平均置信度 | {_fmt_num(summary['route_confidence_avg'], 2)} |",
        f"| Router 缺失用例 | {summary['router_missing_cases']} |",
        f"| 工具召回率 | {_fmt_pct(summary['tool_recall'])} |",
        f"| 工具精确率 | {_fmt_pct(summary['tool_precision'])} |",
        f"| 参数准确率 | {_fmt_pct(summary['arg_accuracy'])} |",
        f"| 关键词覆盖率 | {_fmt_pct(summary['keyword_coverage'])} |",
        f"| 失败模式用例 | {summary['failure_mode_cases']} |",
        f"| 失败模式降级说明率 | {_fmt_pct(summary['degradation_rate'])} |",
        f"| 失败模式无编造率 | {_fmt_pct(summary['no_fabrication_rate'])} |",
        f"| 工具错误率 | {_fmt_pct(summary['tool_error_rate'])} |",
        f"| LoopGuard 拦截率 | {_fmt_pct(summary['loop_guard_rate'])} |",
        f"| 重复工具调用 | {summary['trajectory_duplicate_call_count']} |",
        f"| 失败工具调用 | {summary['trajectory_failed_call_count']} |",
        f"| 平均工具调用轮次 | {_fmt_num(summary['tool_call_rounds_avg'], 2)} |",
        f"| 延迟 p50 | {_fmt_num(summary['latency_p50_ms'], 0)} ms |",
        f"| 延迟 p95 | {_fmt_num(summary['latency_p95_ms'], 0)} ms |",
        f"| 输入 tokens | {summary['input_tokens']} |",
        f"| 输出 tokens | {summary['output_tokens']} |",
        f"| 执行异常 | {summary['errors']} |",
        "",
        "## 分类指标",
        "",
        "| 标签 | 用例数 | 通过率 | Router通过 | 槽位准确 | 工具召回 | 工具精确 | 关键词覆盖 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in summary["by_tag"]:
        lines.append(
            f"| {row['tag']} | {row['cases']} | {_fmt_pct(row['pass_rate'])} | "
            f"{_fmt_pct(row['router_pass_rate'])} | {_fmt_pct(row['slot_accuracy'])} | "
            f"{_fmt_pct(row['tool_recall'])} | {_fmt_pct(row['tool_precision'])} | "
            f"{_fmt_pct(row['keyword_coverage'])} |"
        )

    if summary.get("judge"):
        judge = summary["judge"]
        lines += [
            "",
            "## LLM-as-judge",
            "",
            f"共评估 {judge['cases']} 条带参考答案的用例（1-5 分）。",
            "",
            "| 维度 | 平均分 |",
            "|---|---|",
        ]
        for key, value in judge["scores"].items():
            lines.append(f"| {key} | {_fmt_num(value, 2)} |")

    failure_results = [
        result for result in results if result.metrics.get("failure_mode")
    ]
    if failure_results:
        lines += [
            "",
            "## 失败模式用例",
            "",
            "| 用例 | 模式 | 降级说明 | 无编造 | 工具错误率 | LoopGuard | 轮次 | 通过 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for result in failure_results:
            lines.append(
                f"| {result.case_id} | {result.metrics.get('failure_mode') or '-'} | "
                f"{'✅' if result.metrics.get('degradation_ok') else '❌'} | "
                f"{'✅' if result.metrics.get('no_fabrication') else '❌'} | "
                f"{_fmt_pct(result.metrics.get('tool_error_rate'))} | "
                f"{result.metrics.get('loop_guard_count', 0)} | "
                f"{result.tool_call_rounds} | "
                f"{'✅' if result.metrics.get('passed') else '❌'} |"
            )

    failures = [result for result in results if not result.metrics.get("passed")]
    lines += [
        "",
        "## 未通过用例",
        "",
        "| 用例 | 输入 | 原因 |",
        "|---|---|---|",
    ]
    if failures:
        for result in failures:
            lines.append(
                f"| {result.case_id} | {result.input} | {_failure_reasons(result)} |"
            )
    else:
        lines.append("| - | - | 全部通过 |")

    router_failures = [
        result
        for result in results
        if result.metrics.get("router_passed") is False
    ]
    lines += [
        "",
        "## Router 未通过用例",
        "",
        "| 用例 | 意图（期望/预测） | 动作（期望/预测） | 槽位（预测） | 原因 |",
        "|---|---|---|---|---|",
    ]
    if router_failures:
        for result in router_failures:
            expected_action = result.metrics.get("expected_action", "-")
            lines.append(
                f"| {result.case_id} | "
                f"{result.expected_intent or '-'} / {result.predicted_intent or '-'} | "
                f"{expected_action} / {result.predicted_action or '-'} | "
                f"{_fmt_slots(result.predicted_slots)} | "
                f"{_failure_reasons(result)} |"
            )
    else:
        lines.append("| - | - | - | - | 全部通过 |")

    lines += [
        "",
        "## 逐用例结果",
        "",
        "| 用例 | Trace ID | 意图（期望/预测） | 动作（期望/预测） | 槽位（预测） | Router | 通过 | 工具召回 | 参数准确 | 关键词覆盖 | 延迟(ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        intent = (
            f"{result.expected_intent or '-'} / {result.predicted_intent or '-'}"
        )
        router_passed = result.metrics.get("router_passed")
        router_display = "-" if router_passed is None else ("✅" if router_passed else "❌")
        lines.append(
            f"| {result.case_id} | `{result.trace_id or '-'}` | {intent} | "
            f"{result.metrics.get('expected_action', '-')} / {result.predicted_action or '-'} | "
            f"{_fmt_slots(result.predicted_slots)} | "
            f"{router_display} | "
            f"{'✅' if result.metrics.get('passed') else '❌'} | "
            f"{_fmt_pct(result.metrics.get('tool_recall'))} | "
            f"{_fmt_pct(result.metrics.get('arg_accuracy'))} | "
            f"{_fmt_pct(result.metrics.get('keyword_coverage'))} | "
            f"{_fmt_num(result.latency_ms, 0)} |"
        )

    lines += [
        "",
        "> 说明：意图准确率优先使用 Router 输出；工具代理仅用于 legacy / A/B 对比。",
        "> `Router 未通过` 与答案 `通过` 独立：前者只评路由/槽位/动作，后者评工具与答案质量。",
        "> 关键词匹配是确定性粗筛，建议结合 `--judge` 与人工抽检。",
        "",
    ]
    return "\n".join(lines)


def write_agent_report(
    results: list[CaseResult],
    output_dir: str | Path,
    metadata: dict[str, Any],
) -> tuple[Path, Path, dict[str, Any]]:
    summary = summarize_agent_results(results)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = output_path / f"agent_eval_{stamp}.json"
    md_path = output_path / f"agent_eval_{stamp}.md"

    payload = {
        "metadata": metadata,
        "summary": summary,
        "results": [result.model_dump() for result in results],
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(
        render_agent_markdown(summary, results, metadata),
        encoding="utf-8",
    )
    return json_path, md_path, summary


def _attr_values(results: list[RagCaseResult], key: str) -> list[float]:
    """取结果上的检索指标；None 表示该用例没有期望来源或执行失败。"""
    values = []
    for result in results:
        value = getattr(result, key, None)
        if value is not None:
            values.append(float(value))
    return values


def summarize_rag_results(results: list[RagCaseResult]) -> dict[str, Any]:
    total = len(results)
    errors = sum(1 for result in results if result.error)
    source_values = [
        result.source_hit for result in results if result.source_hit is not None
    ]
    latencies = [result.latency_ms for result in results if result.latency_ms > 0]

    tag_groups: dict[str, list[RagCaseResult]] = defaultdict(list)
    for result in results:
        for tag in result.tags or ["untagged"]:
            tag_groups[tag].append(result)

    by_tag = []
    for tag, group in sorted(tag_groups.items()):
        answer_group = [
            result
            for result in group
            if not result.error and not result.retrieval_only
        ]
        by_tag.append(
            {
                "tag": tag,
                "cases": len(group),
                "recall_at_k": _avg(_attr_values(group, "recall_at_k")),
                "mrr": _avg(_attr_values(group, "mrr")),
                "hit_at_1": _avg(_attr_values(group, "hit_at_1")),
                "keyword_coverage": (
                    _avg([result.keyword_coverage for result in answer_group])
                    if answer_group
                    else None
                ),
                "citation_coverage": (
                    _avg(_attr_values(answer_group, "citation_coverage"))
                    if answer_group
                    else None
                ),
            }
        )

    answer_results = [
        result
        for result in results
        if not result.error and not result.retrieval_only
    ]
    return {
        "cases": total,
        "errors": errors,
        "source_hit_rate": (
            sum(1 for value in source_values if value) / len(source_values)
            if source_values
            else None
        ),
        "recall_at_k": _avg(_attr_values(results, "recall_at_k")),
        "mrr": _avg(_attr_values(results, "mrr")),
        "ndcg_at_k": _avg(_attr_values(results, "ndcg_at_k")),
        "hit_at_1": _avg(_attr_values(results, "hit_at_1")),
        "mean_retrieval_k": _avg(_attr_values(results, "retrieval_k")),
        "keyword_coverage": (
            _avg([result.keyword_coverage for result in answer_results])
            if answer_results
            else None
        ),
        "citation_validity": _avg(
            _attr_values(answer_results, "citation_validity")
        ),
        "citation_coverage": _avg(
            _attr_values(answer_results, "citation_coverage")
        ),
        "citation_source_precision": _avg(
            _attr_values(answer_results, "citation_source_precision")
        ),
        "expected_source_cited_rate": _avg(
            _attr_values(answer_results, "expected_source_cited")
        ),
        "uncited_answers": sum(
            1 for result in answer_results if result.citation_count == 0
        ),
        "citation_count_total": sum(
            result.citation_count for result in answer_results
        ),
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "by_tag": by_tag,
    }


def render_rag_markdown(
    summary: dict[str, Any],
    results: list[RagCaseResult],
    metadata: dict[str, Any],
) -> str:
    lines = ["# RAG 评测报告", "", "## 运行信息", ""]
    for key, value in metadata.items():
        lines.append(f"- **{key}**: {value}")

    lines += [
        "",
        "## 汇总指标",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 用例数 | {summary['cases']} |",
        f"| 命中期望来源 | {_fmt_pct(summary['source_hit_rate'])} |",
        f"| Recall@k（来源级） | {_fmt_pct(summary['recall_at_k'])} |",
        f"| MRR | {_fmt_num(summary['mrr'], 3)} |",
        f"| nDCG@k | {_fmt_num(summary['ndcg_at_k'], 3)} |",
        f"| Hit@1 | {_fmt_pct(summary['hit_at_1'])} |",
        f"| 平均检索条数 | {_fmt_num(summary['mean_retrieval_k'], 1)} |",
        f"| 关键词覆盖率 | {_fmt_pct(summary['keyword_coverage'])} |",
        f"| 引用有效率 | {_fmt_pct(summary['citation_validity'])} |",
        f"| 引用覆盖率（段落级） | {_fmt_pct(summary['citation_coverage'])} |",
        f"| 引用来源准确率 | {_fmt_pct(summary['citation_source_precision'])} |",
        f"| 期望来源被引用率 | {_fmt_pct(summary['expected_source_cited_rate'])} |",
        f"| 无引用回答数 | {summary['uncited_answers']} |",
        f"| 延迟 p50 | {_fmt_num(summary['latency_p50_ms'], 0)} ms |",
        f"| 延迟 p95 | {_fmt_num(summary['latency_p95_ms'], 0)} ms |",
        f"| 执行异常 | {summary['errors']} |",
        "",
        "## 分类指标",
        "",
        "| 标签 | 用例数 | Recall@k | MRR | Hit@1 | 关键词覆盖 | 引用覆盖 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary["by_tag"]:
        lines.append(
            f"| {row['tag']} | {row['cases']} | "
            f"{_fmt_pct(row['recall_at_k'])} | "
            f"{_fmt_num(row['mrr'], 3)} | "
            f"{_fmt_pct(row['hit_at_1'])} | "
            f"{_fmt_pct(row['keyword_coverage'])} | "
            f"{_fmt_pct(row['citation_coverage'])} |"
        )

    lines += [
        "",
        "## 逐用例结果",
        "",
        "| 用例 | 期望来源 | 实际来源 | 首次命中 | Recall@k | MRR | nDCG@k | 关键词覆盖 | 引用数 | 引用有效 | 引用覆盖 | 来源准确 | 延迟(ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        rank = (
            "-"
            if result.first_relevant_rank is None
            else str(result.first_relevant_rank)
        )
        lines.append(
            f"| {result.case_id} | {result.expected_source or '-'} | "
            f"{', '.join(result.retrieved_sources) or '-'} | "
            f"{rank} | "
            f"{_fmt_pct(result.recall_at_k)} | "
            f"{_fmt_num(result.mrr, 3)} | "
            f"{_fmt_num(result.ndcg_at_k, 3)} | "
            f"{'-' if result.retrieval_only else _fmt_pct(result.keyword_coverage)} | "
            f"{'-' if result.retrieval_only else result.citation_count} | "
            f"{_fmt_pct(result.citation_validity)} | "
            f"{_fmt_pct(result.citation_coverage)} | "
            f"{_fmt_pct(result.citation_source_precision)} | "
            f"{_fmt_num(result.latency_ms, 0)} |"
        )

    lines += [
        "",
        "> 说明：Recall@k / MRR / nDCG@k 是来源级检索指标，来源命中等价于 Recall@k=1。",
        "> 关键词覆盖是确定性粗筛；检索指标不评估回答忠实度，建议结合人工抽检或 LLM-as-judge。",
        "> 引用有效率 = 有效引用编号/去重引用编号；引用覆盖率为段落级代理；引用来源准确率仅对配置 expected_source 的用例计算。",
        "",
    ]
    return "\n".join(lines)


def write_rag_report(
    results: list[RagCaseResult],
    output_dir: str | Path,
    metadata: dict[str, Any],
) -> tuple[Path, Path, dict[str, Any]]:
    summary = summarize_rag_results(results)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = output_path / f"rag_eval_{stamp}.json"
    md_path = output_path / f"rag_eval_{stamp}.md"

    payload = {
        "metadata": metadata,
        "summary": summary,
        "results": [result.model_dump() for result in results],
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(
        render_rag_markdown(summary, results, metadata),
        encoding="utf-8",
    )
    return json_path, md_path, summary
