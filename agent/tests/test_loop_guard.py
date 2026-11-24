"""Loop guard 自检：工具预算、重复调用抑制、recursion_limit 配置。"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ToolCallRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from agent.loop_guard import (
    AgentLoopConfig,
    GUARD_BUDGET_MESSAGE,
    GUARD_DUPLICATE_MESSAGE,
    build_loop_guard_model_middleware,
    build_loop_guard_tool_middleware,
    count_turn_tool_calls,
    find_duplicate_tool_call,
    tool_call_position,
)


def _fake_model() -> FakeListChatModel:
    return FakeListChatModel(responses=["ok"])


def _call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id}


def test_config_and_disable() -> None:
    config = AgentLoopConfig.from_config(
        {
            "agent_loop": {
                "enabled": False,
                "recursion_limit": 12,
                "max_tool_calls": 3,
                "suppress_duplicate_tool_calls": False,
            }
        }
    )
    assert config.enabled is False
    assert config.recursion_limit == 12
    assert config.max_tool_calls == 3
    assert config.suppress_duplicate_tool_calls is False
    assert build_loop_guard_model_middleware(config) is None
    assert build_loop_guard_tool_middleware(config) is None


def test_count_turn_tool_calls_only_current_turn() -> None:
    old = _call("fetch_metric_data", {"service_name": "order-service"}, "call_old")
    first = _call("fetch_alert_data", {"service_name": "payment-service"}, "call_1")
    second = _call("fetch_log_summary", {"service_name": "payment-service"}, "call_2")
    third = _call("fetch_change_events", {"service_name": "payment-service"}, "call_3")
    messages = [
        HumanMessage(content="old"),
        AIMessage(content="", tool_calls=[old]),
        ToolMessage(content="old-result", tool_call_id="call_old"),
        HumanMessage(content="current"),
        AIMessage(content="", tool_calls=[first, second]),
        ToolMessage(content="r1", tool_call_id="call_1"),
        ToolMessage(content="r2", tool_call_id="call_2"),
        AIMessage(content="", tool_calls=[third]),
        ToolMessage(content="r3", tool_call_id="call_3"),
    ]
    assert count_turn_tool_calls(messages) == 3

    summary = HumanMessage(content="summary", additional_kwargs={"lc_source": "summarization"})
    guard = HumanMessage(
        content="guard",
        additional_kwargs={"lc_source": "loop_guard"},
    )
    messages_with_markers = [summary, *messages, guard]
    assert count_turn_tool_calls(messages_with_markers) == 3


def test_duplicate_detection() -> None:
    first = _call("fetch_metric_data", {"service_name": "payment-service"}, "call_1")
    dup = _call("fetch_metric_data", {"service_name": "payment-service"}, "call_2")
    different = _call("fetch_metric_data", {"service_name": "order-service"}, "call_3")
    messages = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[first]),
        ToolMessage(content="r", tool_call_id="call_1"),
        AIMessage(content="", tool_calls=[dup]),
    ]
    found = find_duplicate_tool_call(messages, dup)
    assert found is not None and found.get("id") == "call_1"
    assert find_duplicate_tool_call(messages, different) is None
    # 当前调用自身不算重复
    assert find_duplicate_tool_call(messages, first) is None
    # 上一轮的同参调用不算当前轮重复
    previous = [
        HumanMessage(content="old"),
        AIMessage(content="", tool_calls=[first]),
        ToolMessage(content="r", tool_call_id="call_1"),
        HumanMessage(content="new"),
        AIMessage(content="", tool_calls=[dup]),
    ]
    assert find_duplicate_tool_call(previous, dup) is None


def test_tool_call_position() -> None:
    first = _call("a", {"x": 1}, "call_1")
    second = _call("b", {"x": 2}, "call_2")
    messages = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[first, second]),
    ]
    assert tool_call_position(messages, first) == (0, 0)
    assert tool_call_position(messages, second) == (0, 1)


def test_model_guard_forces_final() -> None:
    config = AgentLoopConfig(max_tool_calls=2)
    middleware = build_loop_guard_model_middleware(config)
    c1 = _call("fetch_metric_data", {"service_name": "payment-service"}, "call_1")
    c2 = _call("fetch_log_summary", {"service_name": "payment-service"}, "call_2")
    messages = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[c1]),
        ToolMessage(content="r1", tool_call_id="call_1"),
        AIMessage(content="", tool_calls=[c2]),
        ToolMessage(content="r2", tool_call_id="call_2"),
    ]
    request = ModelRequest(model=_fake_model(), messages=messages, tools=[])
    captured: dict = {}

    def handler(req):
        captured["request"] = req
        return AIMessage(content="final")

    result = middleware.wrap_model_call(request, handler)
    assert result.content == "final"
    guarded = captured["request"]
    assert guarded.tools == []
    assert len(guarded.messages) == len(messages) + 1
    assert GUARD_BUDGET_MESSAGE in guarded.messages[-1].content
    assert guarded.messages[-1].additional_kwargs.get("lc_source") == "loop_guard"
    # 原始消息不被修改
    assert len(messages) == 5


def test_model_guard_passes_through_below_budget() -> None:
    config = AgentLoopConfig(max_tool_calls=2)
    middleware = build_loop_guard_model_middleware(config)
    c1 = _call("fetch_metric_data", {"service_name": "payment-service"}, "call_1")
    messages = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[c1]),
        ToolMessage(content="r1", tool_call_id="call_1"),
    ]
    request = ModelRequest(model=_fake_model(), messages=messages, tools=[])
    captured: dict = {}

    def handler(req):
        captured["request"] = req
        return AIMessage(content="ok")

    middleware.wrap_model_call(request, handler)
    assert captured["request"].messages == messages
    assert captured["request"].tools == []


def test_tool_guard_suppresses_duplicate() -> None:
    config = AgentLoopConfig(max_tool_calls=8)
    middleware = build_loop_guard_tool_middleware(config)
    first = _call("fetch_metric_data", {"service_name": "payment-service"}, "call_1")
    dup = _call("fetch_metric_data", {"service_name": "payment-service"}, "call_2")
    messages = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[first]),
        ToolMessage(content="r", tool_call_id="call_1"),
        AIMessage(content="", tool_calls=[dup]),
    ]
    request = ToolCallRequest(
        tool_call=dup,
        tool=None,
        state={"messages": messages},
        runtime=None,
    )
    calls: list[str] = []

    def handler(req):
        calls.append(req.tool_call["id"])
        return ToolMessage(content="executed", tool_call_id=req.tool_call["id"], name="x")

    result = middleware.wrap_tool_call(request, handler)
    assert calls == []
    assert isinstance(result, ToolMessage)
    assert GUARD_DUPLICATE_MESSAGE in result.content
    assert result.tool_call_id == "call_2"


def test_tool_guard_allows_non_duplicate() -> None:
    config = AgentLoopConfig(max_tool_calls=8)
    middleware = build_loop_guard_tool_middleware(config)
    call = _call("fetch_metric_data", {"service_name": "payment-service"}, "call_1")
    messages = [HumanMessage(content="q"), AIMessage(content="", tool_calls=[call])]
    request = ToolCallRequest(
        tool_call=call,
        tool=None,
        state={"messages": messages},
        runtime=None,
    )
    calls: list[str] = []

    def handler(req):
        calls.append(req.tool_call["id"])
        return ToolMessage(content="executed", tool_call_id=req.tool_call["id"], name="x")

    result = middleware.wrap_tool_call(request, handler)
    assert calls == ["call_1"]
    assert result.content == "executed"


def test_tool_guard_blocks_over_budget_parallel_batch() -> None:
    config = AgentLoopConfig(max_tool_calls=1)
    middleware = build_loop_guard_tool_middleware(config)
    first = _call("fetch_metric_data", {"service_name": "payment-service"}, "call_1")
    second = _call("fetch_log_summary", {"service_name": "payment-service"}, "call_2")
    messages = [HumanMessage(content="q"), AIMessage(content="", tool_calls=[first, second])]
    calls: list[str] = []

    def handler(req):
        calls.append(req.tool_call["id"])
        return ToolMessage(content="executed", tool_call_id=req.tool_call["id"], name="x")

    first_request = ToolCallRequest(
        tool_call=first, tool=None, state={"messages": messages}, runtime=None
    )
    second_request = ToolCallRequest(
        tool_call=second, tool=None, state={"messages": messages}, runtime=None
    )
    first_result = middleware.wrap_tool_call(first_request, handler)
    second_result = middleware.wrap_tool_call(second_request, handler)
    assert calls == ["call_1"]
    assert first_result.content == "executed"
    assert "[LOOP_GUARD]" in second_result.content


class _ToolLoopFakeModel(BaseChatModel):
    """按顺序返回 AIMessage；bind_tools 返回自身，用于无 Key 的图级测试。"""

    responses: list[AIMessage]
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "tool-loop-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        response = self.responses[min(self.index, len(self.responses) - 1)]
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=response)])

    def bind_tools(self, tools, **kwargs):
        return self


def test_graph_integration_duplicate_suppressed() -> None:
    calls: list[str] = []

    @tool
    def dummy_tool(x: str) -> str:
        """dummy tool for loop guard test"""
        calls.append(x)
        return f"result-{x}"

    config = AgentLoopConfig(max_tool_calls=8)
    model = _ToolLoopFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "dummy_tool", "args": {"x": "a"}, "id": "call_1"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "dummy_tool", "args": {"x": "a"}, "id": "call_2"}
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_agent(
        model=model,
        tools=[dummy_tool],
        middleware=[
            build_loop_guard_model_middleware(config),
            build_loop_guard_tool_middleware(config),
        ],
    )
    result = agent.invoke({"messages": [HumanMessage(content="go")]})
    assert calls == ["a"]
    guard = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
        and "[LOOP_GUARD]" in message.content
    ]
    assert guard
    assert result["messages"][-1].content == "done"


def test_graph_integration_budget_blocks_tool() -> None:
    calls: list[str] = []

    @tool
    def dummy_tool(x: str) -> str:
        """dummy tool for loop guard test"""
        calls.append(x)
        return f"result-{x}"

    config = AgentLoopConfig(max_tool_calls=1)
    model = _ToolLoopFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "dummy_tool", "args": {"x": "a"}, "id": "call_1"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "dummy_tool", "args": {"x": "b"}, "id": "call_2"}
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_agent(
        model=model,
        tools=[dummy_tool],
        middleware=[
            build_loop_guard_model_middleware(config),
            build_loop_guard_tool_middleware(config),
        ],
    )
    result = agent.invoke({"messages": [HumanMessage(content="go")]})
    assert calls == ["a"]
    guard = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
        and "工具调用已达上限" in message.content
    ]
    assert guard
    assert result["messages"][-1].content == "done"


def main() -> int:
    tests = [
        test_config_and_disable,
        test_count_turn_tool_calls_only_current_turn,
        test_duplicate_detection,
        test_tool_call_position,
        test_model_guard_forces_final,
        test_model_guard_passes_through_below_budget,
        test_tool_guard_suppresses_duplicate,
        test_tool_guard_allows_non_duplicate,
        test_tool_guard_blocks_over_budget_parallel_batch,
        test_graph_integration_duplicate_suppressed,
        test_graph_integration_budget_blocks_tool,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"{len(tests)}/{len(tests)} loop guard 自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
