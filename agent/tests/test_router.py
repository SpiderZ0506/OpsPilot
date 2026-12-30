"""Router 纯策略自检；使用假 LLM，不消耗 token。

运行：
    python -m agent.tests.test_router
"""

from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from agent.router import (
    RouteDecision,
    RouterConfig,
    build_clarification_question,
    heuristic_decision,
    is_slot_only_answer,
    normalize_service_name,
    normalize_time_range,
    route_query,
)


CONFIG = RouterConfig(enabled=True, min_confidence=0.35, validate_services=True)


def fake_llm(
    intent: str,
    confidence: float = 0.9,
    service_name: str | None = None,
    time_range: str | None = None,
    inherit_previous_slots: bool = False,
):
    return RunnableLambda(
        lambda _: RouteDecision(
            intent=intent,  # type: ignore[arg-type]
            confidence=confidence,
            service_name=service_name,
            time_range=time_range,
            inherit_previous_slots=inherit_previous_slots,
            reason="fake",
        )
    )


def test_normalization() -> None:
    assert normalize_service_name("订单服务") == "order-service"
    assert normalize_service_name("order service") == "order-service"
    assert normalize_service_name("mysql-service") == "mysql-service"
    assert normalize_time_range("今日") == "今天"
    assert normalize_time_range("最近一个月") == "本月"
    assert normalize_time_range("最近24小时") == "最近24小时"
    assert normalize_time_range("本周") == "本周"


def test_clarification_cases() -> None:
    clar_001 = route_query(
        "分析一下最近1小时的异常情况",
        llm=fake_llm("incident_analysis", time_range="最近1小时"),
        config=CONFIG,
    )
    assert clar_001.intent == "clarification"
    assert clar_001.action == "clarify"
    assert clar_001.pending_intent == "incident_analysis"
    assert clar_001.missing_slots == ["service_name"]

    clar_002 = route_query(
        "生成运行报告",
        llm=fake_llm("report_generation"),
        config=CONFIG,
    )
    assert clar_002.intent == "clarification"
    assert clar_002.pending_intent == "report_generation"
    assert clar_002.missing_slots == ["service_name", "time_range"]

    clar_003 = route_query(
        "看一下 order-service 的情况",
        llm=fake_llm("incident_analysis", service_name="order-service"),
        config=CONFIG,
    )
    assert clar_003.intent == "clarification"
    assert clar_003.service_name == "order-service"
    assert clar_003.missing_slots == ["time_range"]


def test_unknown_service_and_low_confidence() -> None:
    unknown = route_query(
        "分析一下 mysql-service 最近1小时的异常",
        llm=fake_llm(
            "incident_analysis",
            service_name="mysql-service",
            time_range="最近1小时",
        ),
        config=CONFIG,
    )
    assert unknown.action == "clarify"
    assert unknown.missing_slots == ["service_name"]

    low_incident = route_query(
        "order-service 今天怎么样",
        llm=fake_llm(
            "incident_analysis",
            confidence=0.2,
            service_name="order-service",
            time_range="今天",
        ),
        config=CONFIG,
    )
    assert low_incident.action == "clarify"
    assert low_incident.missing_slots == ["intent"]

    low_knowledge = route_query(
        "CPU 使用率过高怎么排查",
        llm=fake_llm("knowledge_qa", confidence=0.2),
        config=CONFIG,
    )
    assert low_knowledge.action == "answer"
    assert low_knowledge.intent == "knowledge_qa"


def test_stale_slots_cleared() -> None:
    result = route_query(
        "生成运行报告",
        previous={
            "service_name": "order-service",
            "time_range": "今天",
            "intent": "incident_analysis",
            "pending_intent": None,
            "awaiting_clarification": False,
        },
        llm=fake_llm("report_generation"),
        config=CONFIG,
    )
    assert result.service_name is None
    assert result.time_range is None
    assert result.missing_slots == ["service_name", "time_range"]


def test_slot_only_followup_skips_llm() -> None:
    def fail_llm(_):
        raise AssertionError("slot-only follow-up 不应该调用 LLM")

    result = route_query(
        "今天",
        previous={
            "service_name": "order-service",
            "time_range": None,
            "intent": "clarification",
            "pending_intent": "incident_analysis",
            "awaiting_clarification": True,
        },
        llm=RunnableLambda(fail_llm),
        config=CONFIG,
    )
    assert result.intent == "incident_analysis"
    assert result.action == "answer"
    assert result.service_name == "order-service"
    assert result.time_range == "今天"


def test_slot_only_detection() -> None:
    assert is_slot_only_answer("order-service 今天")
    assert is_slot_only_answer("今天")
    assert is_slot_only_answer("order-service")
    assert is_slot_only_answer("那 payment-service 呢？")
    assert not is_slot_only_answer("分析 order-service 的异常")
    assert not is_slot_only_answer("order-service 今天有什么主要告警")


def test_heuristic() -> None:
    assert heuristic_decision("CPU 使用率过高一般怎么排查").intent == "knowledge_qa"
    assert heuristic_decision("告警处理的一般步骤是什么").intent == "knowledge_qa"
    assert heuristic_decision("gateway-service 今天运行情况怎么样").intent == "incident_analysis"
    assert heuristic_decision("payment-service 今天异常，可能影响哪些下游").intent == "topology_impact"
    assert heuristic_decision(
        "复盘 order-service 最近1小时支付链路故障：关联上下游服务的变更，定位根因，确认回滚是否完成以及恢复验证结果。"
    ).intent == "incident_analysis"
    assert heuristic_decision("今天天气怎么样").intent == "out_of_scope"
    assert heuristic_decision("帮我写一首诗").intent == "out_of_scope"


def test_clarification_text_keywords() -> None:
    service_text = build_clarification_question(
        ["service_name"], "incident_analysis", None, "最近1小时"
    )
    assert "哪个服务" in service_text and "请提供" in service_text

    both_text = build_clarification_question(
        ["service_name", "time_range"], "report_generation"
    )
    assert "服务名" in both_text and "时间范围" in both_text

    time_text = build_clarification_question(
        ["time_range"], "incident_analysis", "order-service"
    )
    assert "时间范围" in time_text


def main() -> None:
    tests = [
        test_normalization,
        test_clarification_cases,
        test_unknown_service_and_low_confidence,
        test_stale_slots_cleared,
        test_slot_only_followup_skips_llm,
        test_slot_only_detection,
        test_heuristic,
        test_clarification_text_keywords,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"\n{len(tests)} 个 Router 自检全部通过")


if __name__ == "__main__":
    main()
