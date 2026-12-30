"""LangGraph 父图与按意图拆分的子图。

父图：route_intent -> clarify / out_of_scope / 四个业务子图。
子图：直接使用 create_agent，共享 RouterState 和父图的 checkpointer。
"""

from __future__ import annotations

from typing import Any, Callable

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langgraph.graph import END, START, StateGraph

from agent.context import ContextConfig, build_trim_middleware
from agent.incident_scope import pending_incident_services
from agent.loop_guard import (
    AgentLoopConfig,
    build_loop_guard_model_middleware,
    build_loop_guard_tool_middleware,
)
from agent.router import (
    RouterConfig,
    RouterState,
    clarify_node,
    out_of_scope_node,
    route_after_router,
    route_node,
)
from agent.tools.middleware import log_before_model, monitor_tool, report_prompt_switch
from utils.prompt_loader import (
    load_incident_prompts,
    load_knowledge_qa_prompts,
    load_report_prompts,
    load_report_router_prompts,
    load_system_prompts,
    load_topology_prompts,
)


def _slot_suffix(
    state: dict[str, Any], include_time: bool = True, *, allow_related_services: bool = False,
) -> str:
    service = state.get("service_name") or "未指定"
    time_range = state.get("time_range") or "未指定"
    parts = [f"service_name={service}"]
    if include_time:
        parts.append(f"time_range={time_range}")
    constraint = (
        "保留入口服务；多服务事故可根据拓扑和日志扩展相关服务，时间范围保持一致。"
        if allow_related_services else "不要自行更换服务或时间范围。"
    )
    return (
        "\n\n【路由槽位】"
        + "；".join(parts)
        + "。请直接使用这些参数调用工具，不要调用 get_target_service/get_time_range；"
        + constraint
    )


def _make_role_prompt(
    base_loader: Callable[[], str],
    *,
    include_slots: bool = True,
    include_time: bool = True,
    allow_related_services: bool = False,
):
    def _prompt(request: ModelRequest) -> str:
        text = base_loader()
        if include_slots:
            text += _slot_suffix(
                request.state, include_time, allow_related_services=allow_related_services,
            )
        if allow_related_services:
            pending = pending_incident_services(request.state)
            if pending:
                text += (
                    "\n【当前轮调查待办】拓扑已确认但尚未成功取得聚合数据的服务："
                    + ", ".join(pending)
                    + "。请在工具预算内继续调用 fetch_report_data，时间范围沿用路由槽位；"
                    "若工具失败或预算不足，明确标注未验证，不能断言健康或恢复。"
                )
        return text

    return dynamic_prompt(_prompt)


knowledge_role_prompt = _make_role_prompt(
    load_knowledge_qa_prompts,
    include_slots=False,
)
incident_role_prompt = _make_role_prompt(
    load_incident_prompts,
    include_slots=True,
    include_time=True,
    allow_related_services=True,
)
report_role_prompt = _make_role_prompt(
    load_report_router_prompts,
    include_slots=True,
    include_time=True,
)
topology_role_prompt = _make_role_prompt(
    load_topology_prompts,
    include_slots=True,
    include_time=False,
)


def build_intent_children(
    model=None,
    context_config: ContextConfig | None = None,
    agent_loop_config: AgentLoopConfig | None = None,
) -> dict[str, Any]:
    """构建四个业务子图。子图不持有 checkpointer，由父图注入。"""
    from agent.tools.agent_tools import (
        fetch_alert_data,
        fetch_change_events,
        fetch_log_summary,
        fetch_metric_data,
        fetch_report_data,
        fetch_service_topology,
        fill_context_for_report,
        rag_summarize,
    )
    from model.factory import chat_model

    model = model or chat_model
    context_config = context_config or ContextConfig.from_config()
    agent_loop_config = agent_loop_config or AgentLoopConfig.from_config()
    loop_guard_model = build_loop_guard_model_middleware(agent_loop_config)
    loop_guard_tool = build_loop_guard_tool_middleware(agent_loop_config)

    def _middleware(role_prompt):
        items = [monitor_tool, log_before_model]
        trim_middleware = build_trim_middleware(context_config)
        if trim_middleware is not None:
            items.append(trim_middleware)
        items.append(role_prompt)
        # loop guard 放最后（最内层）：外层 prompt 裁剪先处理原始消息，
        # 再由 loop guard 追加一次性的收敛提示，避免当前问题被裁掉。
        if loop_guard_model is not None:
            items.append(loop_guard_model)
        if loop_guard_tool is not None:
            items.append(loop_guard_tool)
        return items

    knowledge = create_agent(
        model=model,
        tools=[rag_summarize],
        middleware=_middleware(knowledge_role_prompt),
        state_schema=RouterState,
        checkpointer=None,
        name="knowledge_qa",
    )

    incident = create_agent(
        model=model,
        tools=[
            fetch_alert_data,
            fetch_metric_data,
            fetch_log_summary,
            fetch_change_events,
            fetch_service_topology,
            fetch_report_data,
        ],
        middleware=_middleware(incident_role_prompt),
        state_schema=RouterState,
        checkpointer=None,
        name="incident_analysis",
    )

    report = create_agent(
        model=model,
        tools=[fill_context_for_report, fetch_report_data],
        middleware=_middleware(report_role_prompt),
        state_schema=RouterState,
        checkpointer=None,
        name="report_generation",
    )

    topology = create_agent(
        model=model,
        tools=[fetch_service_topology],
        middleware=_middleware(topology_role_prompt),
        state_schema=RouterState,
        checkpointer=None,
        name="topology_impact",
    )

    return {
        "knowledge_qa": knowledge,
        "incident_analysis": incident,
        "report_generation": report,
        "topology_impact": topology,
    }


def build_router_graph(
    *,
    checkpointer=None,
    router_config: RouterConfig | None = None,
    children: dict[str, Any] | None = None,
    route_fn: Callable | None = None,
    context_config: ContextConfig | None = None,
    agent_loop_config: AgentLoopConfig | None = None,
):
    """构建父图。route_fn / children 可在无模型测试中注入。"""
    _ = router_config  # 配置由 route_node 从 agent.yml 读取；保留参数便于测试/扩展
    children = children or build_intent_children(
        context_config=context_config,
        agent_loop_config=agent_loop_config,
    )

    builder = StateGraph(RouterState)
    builder.add_node("route_intent", route_fn or route_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("out_of_scope", out_of_scope_node)
    for name, child in children.items():
        builder.add_node(name, child)

    builder.add_edge(START, "route_intent")
    builder.add_conditional_edges(
        "route_intent",
        route_after_router,
        {
            "clarify": "clarify",
            "out_of_scope": "out_of_scope",
            "knowledge_qa": "knowledge_qa",
            "incident_analysis": "incident_analysis",
            "report_generation": "report_generation",
            "topology_impact": "topology_impact",
        },
    )

    for name in (
        "clarify",
        "out_of_scope",
        "knowledge_qa",
        "incident_analysis",
        "report_generation",
        "topology_impact",
    ):
        builder.add_edge(name, END)

    return builder.compile(checkpointer=checkpointer)


def build_legacy_agent(
    checkpointer=None,
    context_config: ContextConfig | None = None,
    agent_loop_config: AgentLoopConfig | None = None,
):
    """旧的单 Agent 路径，保留用于回滚和 A/B 对比。"""
    from agent.tools.agent_tools import (
        fetch_alert_data,
        fetch_change_events,
        fetch_log_summary,
        fetch_metric_data,
        fetch_report_data,
        fetch_service_topology,
        fill_context_for_report,
        get_target_service,
        get_time_range,
        rag_summarize,
    )
    from model.factory import chat_model

    context_config = context_config or ContextConfig.from_config()
    agent_loop_config = agent_loop_config or AgentLoopConfig.from_config()
    middleware = [monitor_tool, log_before_model]
    trim_middleware = build_trim_middleware(context_config)
    if trim_middleware is not None:
        middleware.append(trim_middleware)
    middleware.append(report_prompt_switch)
    loop_guard_model = build_loop_guard_model_middleware(agent_loop_config)
    loop_guard_tool = build_loop_guard_tool_middleware(agent_loop_config)
    if loop_guard_model is not None:
        middleware.append(loop_guard_model)
    if loop_guard_tool is not None:
        middleware.append(loop_guard_tool)

    return create_agent(
        model=chat_model,
        system_prompt=load_system_prompts(),
        tools=[
            rag_summarize,
            get_target_service,
            get_time_range,
            fetch_alert_data,
            fetch_metric_data,
            fetch_log_summary,
            fetch_service_topology,
            fetch_report_data,
            fill_context_for_report,
            fetch_change_events,
        ],
        middleware=middleware,
        checkpointer=checkpointer,
    )


def build_agent(
    *,
    router_enabled: bool,
    checkpointer=None,
    router_config: RouterConfig | None = None,
    context_config: ContextConfig | None = None,
    agent_loop_config: AgentLoopConfig | None = None,
):
    agent_loop_config = agent_loop_config or AgentLoopConfig.from_config()
    if router_enabled:
        return build_router_graph(
            checkpointer=checkpointer,
            router_config=router_config,
            context_config=context_config,
            agent_loop_config=agent_loop_config,
        )
    return build_legacy_agent(
        checkpointer=checkpointer,
        context_config=context_config,
        agent_loop_config=agent_loop_config,
    )
