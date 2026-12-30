"""指标与轨迹解析的自检。

兼容两种运行方式：
    python -m eval.tests.test_metrics
    pytest eval/tests/test_metrics.py
"""

from __future__ import annotations

from types import SimpleNamespace

from eval.metrics.answer import keyword_metrics
from eval.metrics.citation import citation_metrics
from eval.metrics.intent import infer_intent_from_tools
from eval.metrics.retrieval import retrieval_metrics
from eval.metrics.slots import (
    action_metrics,
    expected_action_for,
    router_metrics,
    slot_metrics,
)
from eval.metrics.tools import tool_metrics
from eval.metrics.trajectory import trajectory_metrics
from eval.runners.agent_runner import extract_token_usage, extract_tool_calls
from eval.schemas import CaseResult, EvalCase, ToolCallRecord


def test_tool_metrics_recall_precision_and_args() -> None:
    actual = [
        ToolCallRecord(
            name="fetch_metric_data",
            args={"service_name": "order-service", "time_range": "最近1小时"},
        ),
        ToolCallRecord(name="extra_tool", args={}),
    ]
    metrics = tool_metrics(
        ["fetch_metric_data", "fetch_alert_data"],
        {"fetch_metric_data": {"service_name": "order-service"}},
        actual,
    )
    assert metrics["tool_recall"] == 0.5
    assert metrics["tool_precision"] == 0.5
    assert metrics["arg_accuracy"] == 1.0
    assert metrics["missing_tools"] == ["fetch_alert_data"]


def test_tool_metrics_empty_expected() -> None:
    metrics = tool_metrics([], {}, [])
    assert metrics["tool_recall"] == 1.0
    assert metrics["tool_precision"] == 1.0
    assert metrics["arg_accuracy"] == 1.0


def test_trajectory_metrics_records_retries_and_failures() -> None:
    args = {"service_name": "order-service", "time_range": "最近1小时"}
    metrics = trajectory_metrics(
        ["fetch_metric_data"],
        {"fetch_metric_data": args},
        [
            ToolCallRecord(name="fetch_metric_data", args=args, result='{"ok":false}'),
            ToolCallRecord(name="fetch_metric_data", args=args, result='{"cpu":83}'),
        ],
    )
    assert metrics["tool_recall"] == 1.0
    assert metrics["tool_arg_accuracy"] == 1.0
    assert metrics["duplicate_call_count"] == 1
    assert metrics["failed_call_count"] == 1
    assert [step["status"] for step in metrics["trajectory_steps"]] == ["error", "success"]


def test_trajectory_metrics_requires_each_service_signature() -> None:
    metrics = trajectory_metrics(
        ["fetch_report_data"],
        {
            "fetch_report_data": [
                {"service_name": "order-service", "time_range": "最近1小时"},
                {"service_name": "payment-service", "time_range": "最近1小时"},
            ]
        },
        [
            ToolCallRecord(name="fetch_report_data", args={"service_name": "order-service", "time_range": "最近1小时"}),
            ToolCallRecord(name="fetch_report_data", args={"service_name": "payment-service", "time_range": "最近1小时"}),
        ],
    )
    assert metrics["tool_arg_accuracy"] == 1.0
    assert len(metrics["arg_checks"]) == 2
    assert all(check["matched"] for check in metrics["arg_checks"])
    missing_service = trajectory_metrics(
        ["fetch_report_data"],
        {"fetch_report_data": [check["expected"] for check in metrics["arg_checks"]]},
        [ToolCallRecord(
            name="fetch_report_data",
            args={"service_name": "order-service", "time_range": "最近1小时"},
        )],
    )
    assert missing_service["tool_recall"] == 1.0
    assert missing_service["tool_arg_accuracy"] == 0.5
    assert missing_service["arg_checks"][1]["matched"] is False


def test_keyword_metrics() -> None:
    metrics = keyword_metrics(
        "CPU 使用率过高，请查看进程和日志。",
        ["CPU"],
        [["进程", "线程"]],
        ["内存泄漏"],
    )
    assert metrics["keyword_coverage"] == 1.0
    assert metrics["forbidden_hit"] is False


def test_keyword_metrics_forbidden() -> None:
    metrics = keyword_metrics("内存泄漏导致 OOM", [], [], ["内存泄漏"])
    assert metrics["forbidden_hit"] is True


def test_retrieval_metrics_hit_at_1() -> None:
    metrics = retrieval_metrics(["a.txt", "b.txt"], "a.txt")
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg_at_k"] == 1.0
    assert metrics["hit_at_1"] is True
    assert metrics["first_relevant_rank"] == 1


def test_retrieval_metrics_hit_at_3() -> None:
    metrics = retrieval_metrics(["x.txt", "y.txt", "a.txt"], "a.txt")
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1 / 3
    assert metrics["hit_at_1"] is False
    assert metrics["first_relevant_rank"] == 3


def test_retrieval_metrics_miss() -> None:
    metrics = retrieval_metrics(["x.txt", "y.txt"], "a.txt")
    assert metrics["recall_at_k"] == 0.0
    assert metrics["mrr"] == 0.0
    assert metrics["ndcg_at_k"] == 0.0
    assert metrics["hit_at_1"] is False
    assert metrics["first_relevant_rank"] is None


def test_retrieval_metrics_no_expected_source() -> None:
    metrics = retrieval_metrics(["x.txt"], None)
    assert metrics["recall_at_k"] is None
    assert metrics["mrr"] is None
    assert metrics["ndcg_at_k"] is None
    assert metrics["hit_at_1"] is None


def test_citation_metrics_valid_and_source_hit() -> None:
    metrics = citation_metrics(
        "CPU 持续过高时先看进程 [1]，再核对日志 [2]。",
        ["cpu_high_usage.txt", "cpu_high_usage.txt"],
        "cpu_high_usage.txt",
    )
    assert metrics["citation_count"] == 2
    assert metrics["distinct_citations"] == [1, 2]
    assert metrics["citation_validity"] == 1.0
    assert metrics["citation_coverage"] == 1.0
    assert metrics["citation_source_precision"] == 1.0
    assert metrics["expected_source_cited"] is True
    assert metrics["uncited"] is False


def test_citation_metrics_invalid_index() -> None:
    metrics = citation_metrics(
        "结论一 [1]，结论二 [9]。",
        ["a.txt"],
        "a.txt",
    )
    assert metrics["citation_validity"] == 0.5
    assert metrics["invalid_citations"] == [9]
    assert metrics["citation_source_precision"] == 1.0


def test_citation_metrics_wrong_source() -> None:
    metrics = citation_metrics(
        "先看 [1]，再看 [2]。",
        ["wrong.txt", "right.txt"],
        "right.txt",
    )
    assert metrics["citation_source_precision"] == 0.5
    assert metrics["expected_source_cited"] is True
    assert metrics["cited_sources"] == ["right.txt", "wrong.txt"]


def test_citation_metrics_uncited_and_fullwidth() -> None:
    uncited = citation_metrics(
        "这段回答没有任何引用。\n参考资料：\n[1] a.txt",
        ["a.txt"],
        "a.txt",
    )
    assert uncited["citation_count"] == 0
    assert uncited["citation_validity"] is None
    assert uncited["uncited"] is True

    fullwidth = citation_metrics(
        "先看【参考资料1】的步骤。",
        ["a.txt"],
        "a.txt",
    )
    assert fullwidth["distinct_citations"] == [1]
    assert fullwidth["citation_validity"] == 1.0


def test_citation_metrics_paragraph_coverage() -> None:
    metrics = citation_metrics(
        "排查步骤如下：\n\n第一步先看进程 [1]。\n\n第二步核对日志 [2]。",
        ["a.txt", "a.txt"],
        "a.txt",
    )
    assert metrics["total_blocks"] == 2
    assert metrics["cited_blocks"] == 2
    assert metrics["citation_coverage"] == 1.0

    partial = citation_metrics(
        "第一步先看进程 [1]。\n\n第二步观察 30 分钟。",
        ["a.txt"],
        "a.txt",
    )
    assert partial["citation_coverage"] == 0.5


def test_citation_metrics_no_content() -> None:
    metrics = citation_metrics("", [], None)
    assert metrics["citation_count"] == 0
    assert metrics["citation_coverage"] is None
    assert metrics["citation_source_precision"] is None


def test_slot_metrics() -> None:
    metrics = slot_metrics(
        {"service_name": "order-service"},
        {"service_name": "order-service", "time_range": "今天"},
    )
    assert metrics["slot_accuracy"] == 1.0
    assert metrics["slot_extra"] == ["time_range"]

    empty = slot_metrics({}, {"service_name": "order-service"})
    assert empty["slot_accuracy"] is None

    mismatch = slot_metrics(
        {"service_name": "order-service", "time_range": "今天"},
        {"service_name": "order-service", "time_range": "本周"},
    )
    assert mismatch["slot_accuracy"] == 0.5
    assert mismatch["slot_mismatches"] == ["time_range"]


def test_action_and_router_metrics() -> None:
    case = EvalCase(
        id="clar-test",
        input="分析一下最近1小时的异常",
        expected_intent="clarification",
        expected_action="clarify",
        expected_missing_slots=["service_name"],
    )
    result = CaseResult(
        case_id="clar-test",
        input=case.input,
        predicted_intent="clarification",
        predicted_action="clarify",
        predicted_slots={"time_range": "最近1小时"},
        predicted_missing_slots=["service_name"],
        intent_source="router",
        intent_proxy="incident_analysis",
        tool_calls=[],
    )
    metrics = action_metrics(case, result)
    assert metrics["action_correct"] is True
    assert metrics["missing_slot_correct"] is True
    assert metrics["no_tools"] is True

    router = router_metrics(case, result)
    assert router["router_passed"] is True
    assert router["intent_correct"] is True
    assert router["slot_accuracy"] is None

    legacy = CaseResult(
        case_id="legacy",
        input="q",
        predicted_intent="incident_analysis",
        intent_source="tool_proxy",
    )
    assert router_metrics(case, legacy)["router_passed"] is None
    assert expected_action_for(case) == "clarify"


def test_infer_intent() -> None:
    report = infer_intent_from_tools(
        [ToolCallRecord(name="fill_context_for_report")]
    )
    assert report == "report_generation"

    topology = infer_intent_from_tools(
        [ToolCallRecord(name="fetch_service_topology")]
    )
    assert topology == "topology_impact"

    rag = infer_intent_from_tools([ToolCallRecord(name="rag_summarize")])
    assert rag == "knowledge_qa"

    empty = infer_intent_from_tools([])
    assert empty == "out_of_scope"


def test_extract_tool_calls_and_tokens() -> None:
    messages = [
        SimpleNamespace(
            tool_calls=[
                {
                    "name": "fetch_metric_data",
                    "args": {"service_name": "order-service"},
                    "id": "call_1",
                }
            ],
            additional_kwargs={},
            type="ai",
            usage_metadata={"input_tokens": 12, "output_tokens": 4},
            content="",
        ),
        SimpleNamespace(
            tool_calls=[],
            additional_kwargs={},
            type="tool",
            tool_call_id="call_1",
            content="cpu_usage=83%",
        ),
    ]
    result = {"messages": messages}
    calls = extract_tool_calls(result)
    assert len(calls) == 1
    assert calls[0].name == "fetch_metric_data"
    assert calls[0].result == "cpu_usage=83%"
    assert extract_token_usage(result) == (12, 4)


def main() -> None:
    tests = [
        test_tool_metrics_recall_precision_and_args,
        test_tool_metrics_empty_expected,
        test_trajectory_metrics_records_retries_and_failures,
        test_trajectory_metrics_requires_each_service_signature,
        test_keyword_metrics,
        test_keyword_metrics_forbidden,
        test_retrieval_metrics_hit_at_1,
        test_retrieval_metrics_hit_at_3,
        test_retrieval_metrics_miss,
        test_retrieval_metrics_no_expected_source,
        test_citation_metrics_valid_and_source_hit,
        test_citation_metrics_invalid_index,
        test_citation_metrics_wrong_source,
        test_citation_metrics_uncited_and_fullwidth,
        test_citation_metrics_paragraph_coverage,
        test_citation_metrics_no_content,
        test_slot_metrics,
        test_action_and_router_metrics,
        test_infer_intent,
        test_extract_tool_calls_and_tokens,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"\n{len(tests)} 个自检全部通过")


if __name__ == "__main__":
    main()
