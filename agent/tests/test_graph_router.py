"""父图 + 子图结构自检；使用假 route/child，不调用模型。

运行：
    python -m agent.tests.test_graph_router
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agent.graph import build_router_graph
from agent.router import RouterState


def make_child(name: str):
    builder = StateGraph(RouterState)

    def node(state):
        return {"messages": [AIMessage(content=f"{name} answer")]}

    builder.add_node(name, node)
    builder.add_edge(START, name)
    builder.add_edge(name, END)
    return builder.compile()


def fake_route(state, runtime=None):
    text = state["messages"][-1].content
    if "clarify" in text:
        return {
            "intent": "clarification",
            "pending_intent": "incident_analysis",
            "action": "clarify",
            "confidence": 0.9,
            "service_name": None,
            "time_range": "最近1小时",
            "missing_slots": ["service_name"],
            "awaiting_clarification": True,
            "route_reason": "fake",
            "route_source": "fake",
        }
    if "scope" in text:
        return {
            "intent": "out_of_scope",
            "pending_intent": None,
            "action": "refuse",
            "confidence": 0.9,
            "service_name": None,
            "time_range": None,
            "missing_slots": [],
            "awaiting_clarification": False,
            "route_reason": "fake",
            "route_source": "fake",
        }
    return {
        "intent": "knowledge_qa",
        "pending_intent": None,
        "action": "answer",
        "confidence": 0.9,
        "service_name": None,
        "time_range": None,
        "missing_slots": [],
        "awaiting_clarification": False,
        "route_reason": "fake",
        "route_source": "fake",
    }


def main() -> None:
    children = {
        name: make_child(name)
        for name in (
            "knowledge_qa",
            "incident_analysis",
            "report_generation",
            "topology_impact",
        )
    }
    graph = build_router_graph(
        children=children,
        route_fn=fake_route,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "test-router"}}

    clarify = graph.invoke(
        {"messages": [{"role": "user", "content": "clarify please"}]},
        config=config,
    )
    assert clarify["intent"] == "clarification"
    assert clarify["action"] == "clarify"
    assert "哪个服务" in clarify["messages"][-1].content

    knowledge = graph.invoke(
        {"messages": [{"role": "user", "content": "knowledge please"}]},
        config=config,
    )
    assert knowledge["intent"] == "knowledge_qa"
    assert knowledge["messages"][-1].content == "knowledge_qa answer"

    scope = graph.invoke(
        {"messages": [{"role": "user", "content": "scope please"}]},
        config=config,
    )
    assert scope["intent"] == "out_of_scope"
    assert scope["action"] == "refuse"

    snapshot = graph.get_state(config)
    assert snapshot.values["messages"][-1].content

    print("OK parent graph clarify")
    print("OK parent graph child messages")
    print("OK parent graph out_of_scope")
    print("OK parent graph get_state")
    print("\n4 个父图自检全部通过")


if __name__ == "__main__":
    main()
