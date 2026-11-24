"""流式事件适配自检；使用假 graph，不调用模型。

运行：
    python -m agent.tests.test_events
"""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from agent.events import (
    iter_agent_events,
    normalize_stream_item,
    parse_rag_sources,
)


class FakeGraph:
    def __init__(self, items, state=None):
        self.items = items
        self.state = state or {}

    def stream(self, *args, **kwargs):
        yield from self.items

    def get_state(self, config):
        return SimpleNamespace(values=self.state)


def test_normalize_stream_item() -> None:
    assert normalize_stream_item(((), "updates", {"a": 1})) == ((), "updates", {"a": 1})
    assert normalize_stream_item(("updates", {"a": 1})) == ((), "updates", {"a": 1})
    assert normalize_stream_item(("bad",)) is None


def test_router_token_tool_final() -> None:
    graph = FakeGraph(
        [
            (
                (),
                "updates",
                {
                    "route_intent": {
                        "intent": "knowledge_qa",
                        "action": "answer",
                        "confidence": 0.9,
                        "missing_slots": [],
                        "route_source": "llm",
                    }
                },
            ),
            (
                ("knowledge_qa:1",),
                "messages",
                (AIMessageChunk(content="Hello "), {"langgraph_node": "model"}),
            ),
            (
                ("knowledge_qa:1",),
                "messages",
                (
                    AIMessageChunk(content="", tool_call_chunks=[{"name": "x"}]),
                    {"langgraph_node": "model"},
                ),
            ),
            (
                ("knowledge_qa:1",),
                "updates",
                {
                    "model": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "rag_summarize",
                                        "args": {"query": "x"},
                                        "id": "call_1",
                                    }
                                ],
                            )
                        ]
                    }
                },
            ),
            (
                ("knowledge_qa:1",),
                "updates",
                {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="result",
                                name="rag_summarize",
                                tool_call_id="call_1",
                            )
                        ]
                    }
                },
            ),
            (
                ("knowledge_qa:1",),
                "updates",
                {"model": {"messages": [AIMessage(content="final answer")]}},
            ),
            (
                (),
                "updates",
                {"knowledge_qa": {"messages": [AIMessage(content="final answer")]}},
            ),
        ],
        state={"messages": [AIMessage(content="final answer")]},
    )
    events = list(
        iter_agent_events(
            graph,
            {"messages": []},
            {},
            {},
            memory_enabled=True,
            state_config={},
        )
    )
    assert [event["type"] for event in events] == [
        "route",
        "token",
        "tool_start",
        "tool_end",
        "final",
    ]
    assert events[1]["content"] == "Hello "
    assert events[-1]["content"] == "final answer"


def test_legacy_two_tuple() -> None:
    graph = FakeGraph(
        [
            (
                "updates",
                {
                    "model": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "fetch_alert_data",
                                        "args": {"service_name": "order-service"},
                                        "id": "c2",
                                    }
                                ],
                            )
                        ]
                    }
                },
            ),
            (
                "messages",
                (AIMessageChunk(content="answer"), {"langgraph_node": "model"}),
            ),
            (
                "updates",
                {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="ok",
                                name="fetch_alert_data",
                                tool_call_id="c2",
                            )
                        ]
                    }
                },
            ),
            ("updates", {"model": {"messages": [AIMessage(content="legacy final")]}}),
        ]
    )
    events = list(iter_agent_events(graph, {}, {}, {}, memory_enabled=False))
    assert [event["type"] for event in events] == [
        "tool_start",
        "token",
        "tool_end",
        "final",
    ]
    assert events[-1]["content"] == "legacy final"


def test_clarify_fallback() -> None:
    graph = FakeGraph(
        [
            (
                (),
                "updates",
                {
                    "route_intent": {
                        "intent": "clarification",
                        "action": "clarify",
                        "missing_slots": ["service_name"],
                    }
                },
            ),
            (
                (),
                "updates",
                {"clarify": {"messages": [AIMessage(content="请提供哪个服务？")]}},
            ),
        ]
    )
    events = list(iter_agent_events(graph, {}, {}, {}, memory_enabled=False))
    assert [event["type"] for event in events] == ["route", "token", "final"]
    assert events[1]["content"] == "请提供哪个服务？"


def test_rag_sources_in_tool_end() -> None:
    content = (
        "回答正文\n\n"
        "参考资料：\n"
        "[1]、[2] 标题A / 章节A（a.md）\n"
        "[3] 标题B / 章节B（b.md）"
    )
    graph = FakeGraph(
        [
            (
                (),
                "updates",
                {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content=content,
                                name="rag_summarize",
                                tool_call_id="r1",
                            )
                        ]
                    }
                },
            ),
        ]
    )
    events = list(
        iter_agent_events(graph, {}, {}, {}, memory_enabled=False)
    )
    tool_end = next(event for event in events if event["type"] == "tool_end")
    assert tool_end["sources"] == [
        {
            "indices": [1, 2],
            "title": "标题A",
            "section": "章节A",
            "file": "a.md",
        },
        {
            "indices": [3],
            "title": "标题B",
            "section": "章节B",
            "file": "b.md",
        },
    ]


def test_rag_sources_rejected_when_malformed() -> None:
    valid = "回答\n参考资料：\n[1] 标题 / 章节（a.md）"
    assert parse_rag_sources("回答\n参考资料：\n[1] 缺文件") == []
    assert parse_rag_sources("回答") == []
    assert parse_rag_sources(valid + "\n尾巴") == []

    for name, status in (
        ("fetch_alert_data", "success"),
        ("rag_summarize", "error"),
    ):
        graph = FakeGraph(
            [
                (
                    (),
                    "updates",
                    {
                        "tools": {
                            "messages": [
                                ToolMessage(
                                    content=valid,
                                    name=name,
                                    tool_call_id="x",
                                    status=status,
                                )
                            ]
                        }
                    },
                ),
            ]
        )
        events = list(
            iter_agent_events(graph, {}, {}, {}, memory_enabled=False)
        )
        tool_end = next(
            event for event in events if event["type"] == "tool_end"
        )
        assert "sources" not in tool_end


def test_usage_accumulates_into_final() -> None:
    graph = FakeGraph(
        [
            (
                (),
                "messages",
                (
                    AIMessageChunk(
                        content="",
                        usage_metadata={
                            "input_tokens": 10,
                            "output_tokens": 2,
                            "total_tokens": 12,
                        },
                    ),
                    {"langgraph_node": "model"},
                ),
            ),
            (
                (),
                "messages",
                (
                    AIMessageChunk(
                        content="answer",
                        usage_metadata={
                            "input_tokens": 5,
                            "output_tokens": 1,
                            "total_tokens": 6,
                        },
                    ),
                    {"langgraph_node": "model"},
                ),
            ),
        ]
    )
    events = list(
        iter_agent_events(graph, {}, {}, {}, memory_enabled=False)
    )
    final = next(event for event in events if event["type"] == "final")
    assert final["usage"] == {"input_tokens": 15, "output_tokens": 3}


def main() -> None:
    tests = [
        test_normalize_stream_item,
        test_router_token_tool_final,
        test_legacy_two_tuple,
        test_clarify_fallback,
        test_rag_sources_in_tool_end,
        test_rag_sources_rejected_when_malformed,
        test_usage_accumulates_into_final,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"\n{len(tests)} 个事件适配自检全部通过")


if __name__ == "__main__":
    main()
