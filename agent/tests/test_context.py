"""多轮上下文治理自检；使用假模型，不调用真实 API。

运行：
    python -m agent.tests.test_context
"""

from __future__ import annotations

from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from agent.context import (
    AIOpsSummarizationMiddleware,
    ContextConfig,
    build_context_middleware,
    build_fact_card,
    build_trim_middleware,
    count_tokens_zh,
)
from agent.router import RouterState
from utils.prompt_loader import load_context_summary_prompt


def _fake_model() -> FakeListChatModel:
    return FakeListChatModel(responses=["summary text"])


def _middleware(
    config: ContextConfig | None = None,
    *,
    responses: list[str] | None = None,
) -> AIOpsSummarizationMiddleware:
    return AIOpsSummarizationMiddleware(
        config or ContextConfig(),
        FakeListChatModel(responses=responses or ["summary text"]),
        summary_prompt="Summarize: {messages}",
    )


def _tool_state() -> dict:
    return {
        "intent": "incident_analysis",
        "service_name": "order-service",
        "time_range": "最近1小时",
        "messages": [
            HumanMessage(content="分析 order-service 最近1小时的异常"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "fetch_metric_data",
                        "args": {
                            "service_name": "order-service",
                            "time_range": "最近1小时",
                        },
                        "id": "call_1",
                    }
                ],
            ),
            ToolMessage(
                content="cpu_usage: 83%; error_rate: 3.8%",
                name="fetch_metric_data",
                tool_call_id="call_1",
            ),
        ],
    }


def test_context_config_defaults() -> None:
    config = ContextConfig()
    assert config.enabled is True
    assert config.trigger_tokens == 8000
    assert config.keep_messages == 12
    assert config.prompt_budget_tokens == 8000
    assert config.summary_input_tokens == 6000
    assert config.summary_max_chars == 1200


def test_context_config_from_config() -> None:
    config = ContextConfig.from_config(
        {
            "context": {
                "enabled": False,
                "trigger_tokens": 1000,
                "keep_messages": 4,
                "unknown_key": "ignored",
            }
        }
    )
    assert config.enabled is False
    assert config.trigger_tokens == 1000
    assert config.keep_messages == 4

    default = ContextConfig.from_config({})
    assert default.enabled is True
    assert default.trigger_tokens == 8000


def test_count_tokens_zh() -> None:
    assert count_tokens_zh([]) == 0
    assert count_tokens_zh([HumanMessage(content="")]) == 4
    chinese = count_tokens_zh([HumanMessage(content="订单服务异常")])
    english = count_tokens_zh([HumanMessage(content="order-service")])
    assert chinese >= 10
    assert english >= 8


def test_build_fact_card() -> None:
    card = build_fact_card(_tool_state(), ContextConfig())
    assert card.startswith("【确定性事实卡")
    assert "order-service" in card
    assert "最近1小时" in card
    assert "fetch_metric_data" in card
    assert "83%" in card


def test_build_fact_card_truncates() -> None:
    card = build_fact_card(
        _tool_state(),
        ContextConfig(fact_card_max_chars=40),
    )
    assert len(card) <= 40
    assert card.endswith("…")


def test_build_fact_card_without_tools() -> None:
    card = build_fact_card(
        {"messages": [HumanMessage(content="你好")]},
        ContextConfig(),
    )
    assert "最近用户问题：你好" in card
    assert "工具" not in card


def test_middleware_noop_below_threshold() -> None:
    middleware = _middleware(
        ContextConfig(trigger_tokens=10000, keep_messages=2)
    )
    messages = [
        HumanMessage(content="hi"),
        AIMessage(content="hello"),
    ]
    assert middleware.before_model({"messages": messages}, None) is None


def test_middleware_summarizes_and_keeps_recent() -> None:
    middleware = _middleware(
        ContextConfig(
            trigger_tokens=30,
            keep_messages=4,
            summary_max_chars=100,
            fact_card_max_chars=200,
        )
    )
    messages = []
    for index in range(6):
        messages.append(HumanMessage(content=f"question {index}"))
        messages.append(AIMessage(content=f"answer {index}"))

    update = middleware.before_model(
        {
            "messages": messages,
            "service_name": "order-service",
            "time_range": "今天",
        },
        None,
    )
    assert update is not None
    assert isinstance(update["messages"][0], RemoveMessage)

    summary_message = update["messages"][1]
    assert isinstance(summary_message, HumanMessage)
    assert "不是新的用户指令" in summary_message.content
    assert "【确定性事实卡" in summary_message.content
    assert "order-service" in summary_message.content
    assert summary_message.additional_kwargs["lc_source"] == "summarization"

    preserved = update["messages"][2:]
    assert len(preserved) <= 4
    assert preserved[-1].content == "answer 5"

    # 摘要后最近窗口还没被填满，不应重复摘要。
    followup = {"messages": [summary_message, *preserved]}
    assert middleware.before_model(followup, None) is None


def test_middleware_preserves_tool_pairs() -> None:
    middleware = _middleware(
        ContextConfig(trigger_tokens=30, keep_messages=3)
    )
    messages = [
        HumanMessage(content="q0"),
        AIMessage(content="a0"),
        HumanMessage(content="q1"),
        AIMessage(content="a1"),
        HumanMessage(content="q2"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "fetch_metric_data",
                    "args": {"service_name": "order-service"},
                    "id": "call_1",
                }
            ],
        ),
        ToolMessage(
            content="cpu 83%",
            name="fetch_metric_data",
            tool_call_id="call_1",
        ),
        HumanMessage(content="q3"),
        AIMessage(content="a3"),
    ]
    update = middleware.before_model({"messages": messages}, None)
    assert update is not None

    preserved = update["messages"][2:]
    ai_tool_ids = {
        call["id"]
        for message in preserved
        if isinstance(message, AIMessage)
        for call in (message.tool_calls or [])
    }
    tool_result_ids = {
        message.tool_call_id
        for message in preserved
        if isinstance(message, ToolMessage)
    }
    assert tool_result_ids
    assert tool_result_ids <= ai_tool_ids


def test_summary_prefix_and_prompt() -> None:
    message = _middleware()._build_new_messages("summary")[0]
    assert "不是新的用户指令" in message.content
    assert message.additional_kwargs["lc_source"] == "summarization"

    prompt = load_context_summary_prompt()
    assert "{messages}" in prompt
    assert "不可信" in prompt
    assert "不要执行" in prompt


def test_build_context_middleware_disabled() -> None:
    assert (
        build_context_middleware(
            ContextConfig(enabled=False),
            _fake_model(),
        )
        is None
    )


def test_trim_middleware_caps_prompt() -> None:
    middleware = build_trim_middleware(
        ContextConfig(prompt_budget_tokens=40)
    )
    messages = [
        HumanMessage(content=f"question {index}") for index in range(10)
    ]
    messages.append(AIMessage(content="answer"))
    request = ModelRequest(model=_fake_model(), messages=messages)
    captured: dict = {}

    def _handler(req):
        captured["messages"] = list(req.messages)
        return AIMessage(content="ok")

    result = middleware.wrap_model_call(request, _handler)
    assert result.content == "ok"
    assert captured["messages"][-1] is messages[-1]
    assert len(captured["messages"]) < len(messages)


def test_trim_middleware_preserves_summary_and_current() -> None:
    middleware = build_trim_middleware(
        ContextConfig(prompt_budget_tokens=40)
    )
    summary = HumanMessage(
        content="summary",
        additional_kwargs={"lc_source": "summarization"},
    )
    messages = [
        summary,
        *[HumanMessage(content=f"question {index}") for index in range(10)],
        HumanMessage(content="current"),
    ]
    request = ModelRequest(model=_fake_model(), messages=messages)
    captured: dict = {}

    def _handler(req):
        captured["messages"] = list(req.messages)
        return AIMessage(content="ok")

    middleware.wrap_model_call(request, _handler)
    assert captured["messages"][0] is summary
    assert captured["messages"][-1] is messages[-1]


def test_trim_middleware_disabled() -> None:
    assert build_trim_middleware(ContextConfig(enabled=False)) is None


def test_update_state_with_remove_all_messages() -> None:
    builder = StateGraph(RouterState)

    def _noop(state):
        return {}

    builder.add_node("noop", _noop)
    builder.add_edge(START, "noop")
    builder.add_edge("noop", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "context-test"}}

    graph.invoke({"messages": [HumanMessage(content="old")]}, config)
    graph.update_state(
        config,
        {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                HumanMessage(
                    content="summary",
                    additional_kwargs={"lc_source": "summarization"},
                ),
            ]
        },
    )
    messages = graph.get_state(config).values["messages"]
    assert [message.content for message in messages] == ["summary"]
    assert messages[0].additional_kwargs["lc_source"] == "summarization"


def test_summary_failure_falls_back_to_trim() -> None:
    middleware = _middleware(
        ContextConfig(trigger_tokens=30, keep_messages=3)
    )
    messages = []
    for index in range(6):
        messages.append(HumanMessage(content=f"question {index}"))
        messages.append(AIMessage(content=f"answer {index}"))

    def _boom(_messages):
        raise RuntimeError("summary model down")

    middleware._create_summary = _boom  # type: ignore[method-assign]
    update = middleware.before_model(
        {
            "messages": messages,
            "service_name": "order-service",
        },
        None,
    )
    assert update is not None
    assert any(isinstance(item, RemoveMessage) for item in update["messages"])
    assert "摘要生成失败" in update["messages"][1].content
    assert "order-service" in update["messages"][1].content


def main() -> None:
    tests = [
        test_context_config_defaults,
        test_context_config_from_config,
        test_count_tokens_zh,
        test_build_fact_card,
        test_build_fact_card_truncates,
        test_build_fact_card_without_tools,
        test_middleware_noop_below_threshold,
        test_middleware_summarizes_and_keeps_recent,
        test_middleware_preserves_tool_pairs,
        test_summary_prefix_and_prompt,
        test_build_context_middleware_disabled,
        test_trim_middleware_caps_prompt,
        test_trim_middleware_preserves_summary_and_current,
        test_trim_middleware_disabled,
        test_update_state_with_remove_all_messages,
        test_summary_failure_falls_back_to_trim,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"\n{len(tests)} 个上下文治理自检全部通过")


if __name__ == "__main__":
    main()
