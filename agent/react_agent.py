import sys

# 在 LangChain 之前初始化 LangSmith tracing。
from utils.observability import (
    build_trace_config,
    configure_langsmith,
    flush_traces,
    infer_intent_hint,
    infer_service_hint,
    new_trace_id,
)

configure_langsmith()

from langchain_core.messages import AIMessage

from agent.context import (
    ContextConfig,
    build_context_middleware,
    count_tokens_zh,
)
from agent.events import content_to_text, iter_agent_events
from agent.graph import build_agent
from agent.loop_guard import AgentLoopConfig
from agent.memory import create_sqlite_checkpointer
from agent.router import RouterConfig
from model.factory import chat_model
from utils.logger_handler import logger
from utils.trace_context import get_trace_context, trace_context


_content_to_text = content_to_text


class ReactAgent:
    def __init__(
        self,
        enable_memory: bool = True,
        memory_db_path: str | None = None,
        router_enabled: bool | None = None,
        context_config: ContextConfig | None = None,
        agent_loop_config: AgentLoopConfig | None = None,
    ):
        """
        :param enable_memory: 是否启用 LangGraph checkpointer 多轮记忆。
            离线评测和 CLI 冒烟测试应传 False，避免用例之间互相污染。
        :param memory_db_path: SQLite 路径；为空时读取 config/agent.yml
            的 memory_db_path。
        :param router_enabled: 覆盖 config/agent.yml 的 router.enabled；
            为空时使用配置。config 默认 false，完成定向回归后再切 true。
        :param context_config: 覆盖 config/agent.yml 的 context 段；
            为空时使用配置。评测可用 enabled=False 跑全量历史基线。
        :param agent_loop_config: 覆盖 config/agent.yml 的 agent_loop 段；
            为空时使用配置（工具预算/重复调用抑制/recursion_limit）。
        """
        self._memory_enabled = enable_memory
        self._checkpointer = None
        self._checkpointer_conn = None

        self._router_config = RouterConfig.from_config()
        self._router_enabled = (
            self._router_config.enabled
            if router_enabled is None
            else bool(router_enabled)
        )
        self._context_config = context_config or ContextConfig.from_config()
        self._loop_config = agent_loop_config or AgentLoopConfig.from_config()

        if enable_memory:
            self._checkpointer, self._checkpointer_conn = create_sqlite_checkpointer(
                memory_db_path
            )

        self.agent = build_agent(
            router_enabled=self._router_enabled,
            checkpointer=self._checkpointer,
            router_config=self._router_config,
            context_config=self._context_config,
            agent_loop_config=self._loop_config,
        )
        # 图内 middleware 处理单轮工具循环的膨胀；这里在每轮开始前先压一次，
        # 避免“先拿全量历史调用一次模型、再摘要”的浪费。
        self._context_preparer = (
            build_context_middleware(self._context_config, chat_model)
            if self._memory_enabled
            else None
        )
        logger.info(
            f"[agent] router_enabled={self._router_enabled} "
            f"memory_enabled={self._memory_enabled} "
            f"context_enabled={self._context_config.enabled} "
            f"context_trigger={self._context_config.trigger_tokens} "
            f"loop_guard={self._loop_config.enabled} "
            f"max_tool_calls={self._loop_config.max_tool_calls} "
            f"recursion_limit={self._loop_config.recursion_limit}"
        )

    @property
    def loop_config(self) -> AgentLoopConfig:
        """只读的 loop guard 配置；评测 runner 用其中的 recursion_limit。"""
        return self._loop_config

    def _extract_text(self, result) -> str:
        if isinstance(result, dict):
            messages = result.get("messages", [])
            for message in reversed(messages or []):
                if not isinstance(message, AIMessage):
                    continue
                if getattr(message, "tool_calls", None):
                    continue
                text = content_to_text(getattr(message, "content", ""))
                if text.strip():
                    return text
            if messages:
                return content_to_text(getattr(messages[-1], "content", ""))
        return str(result)

    def _prepare_context(self, config: dict) -> None:
        """每轮开始前按 token 预算做一次滚动摘要。

        图内 middleware 处理单轮工具循环的膨胀；这里先压一次历史，
        避免“首个模型调用先吃全量历史、之后才摘要”的浪费。
        """
        if self._context_preparer is None:
            return
        try:
            snapshot = self.agent.get_state(config)
            values = dict(snapshot.values or {})
            messages = values.get("messages", []) or []
            if not messages:
                return
            if count_tokens_zh(messages) <= self._context_config.trigger_tokens:
                return

            update = self._context_preparer.before_model(values, None)
            if not update:
                return
            self.agent.update_state(config, update)
            logger.info(
                "[context] pre-turn summary applied messages=%d trigger=%d",
                len(messages),
                self._context_config.trigger_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[context] pre-turn 摘要失败，继续本轮：%s: %s",
                type(exc).__name__,
                exc,
            )

    def execute_stream_events(
        self,
        query: str,
        thread_id: str | None = None,
        *,
        entrypoint: str = "app",
        trace_id: str | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict | None = None,
    ):
        """原生流式执行，逐个产出结构化事件。

        事件类型：
        - ``token``: ``{"type": "token", "content": str}``
        - ``tool_start``: ``{"type": "tool_start", "name": str, "args": dict}``
        - ``tool_end``: ``{"type": "tool_end", "name": str, "ok": bool}``
        - ``route``: ``{"type": "route", "intent": str, ...}``（Router 模式新增）
        - ``final``: ``{"type": "final", "content": str, "usage"?: dict}``

        同时给 LangSmith 传 run_id / run_name / tags / metadata；
        trace_id 会作为 LangSmith root run id，并写入本地日志。
        """
        if self._memory_enabled and not thread_id:
            raise ValueError(
                "enable_memory=True 时必须传入 thread_id（通常使用会话 id）"
            )

        current_context = get_trace_context()
        resolved_trace_id = trace_id or current_context["trace_id"]
        if not resolved_trace_id or resolved_trace_id == "-":
            resolved_trace_id = new_trace_id()
        conversation_id = (
            str(thread_id) if thread_id else current_context["conversation_id"]
        )
        resolved_user_id = user_id or current_context["user_id"] or "local"

        observability_state = configure_langsmith()
        hint_metadata = {
            "intent": infer_intent_hint(query),
            "intent_source": "keyword_heuristic",
            "service": infer_service_hint(query),
            "service_source": "query_regex",
            "memory_enabled": self._memory_enabled,
            "router_enabled": self._router_enabled,
            "router_source": "langgraph_router" if self._router_enabled else "legacy",
            "context_enabled": self._context_config.enabled,
            "context_trigger_tokens": self._context_config.trigger_tokens,
            "context_keep_messages": self._context_config.keep_messages,
            "loop_guard_enabled": self._loop_config.enabled,
            "loop_max_tool_calls": self._loop_config.max_tool_calls,
            "loop_recursion_limit": self._loop_config.recursion_limit,
            "chat_model": getattr(chat_model, "model_name", None),
            "streaming": getattr(chat_model, "streaming", None),
        }
        if metadata:
            hint_metadata.update(metadata)

        config = build_trace_config(
            trace_id=resolved_trace_id,
            run_name=f"aiops-agent:{entrypoint}",
            entrypoint=entrypoint,
            tags=tags,
            metadata=hint_metadata,
            conversation_id=conversation_id if conversation_id != "-" else None,
            user_id=resolved_user_id,
            memory_enabled=self._memory_enabled,
            environment=observability_state.get("environment"),
        )
        # LangGraph 默认 25 不是业务语义；显式传入，配合 loop_guard 的工具预算。
        config["recursion_limit"] = self._loop_config.recursion_limit

        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }

        with trace_context(
            resolved_trace_id,
            conversation_id if conversation_id != "-" else None,
            resolved_user_id,
        ):
            logger.info(
                "[request] trace_id=%s conversation_id=%s entrypoint=%s",
                resolved_trace_id,
                conversation_id,
                entrypoint,
            )
            self._prepare_context(config)
            yield from iter_agent_events(
                self.agent,
                input_dict,
                config=config,
                context={"report": False},
                memory_enabled=self._memory_enabled,
                state_config=config if self._memory_enabled else None,
            )

    def execute_stream(self, query: str, thread_id: str | None = None, **kwargs):
        """向后兼容的纯文本流；内部复用 execute_stream_events。"""
        for event in self.execute_stream_events(query, thread_id, **kwargs):
            if event["type"] == "token":
                yield event["content"]

    def close(self) -> None:
        """关闭 checkpointer 的 SQLite 连接；可重复调用。"""
        if self._checkpointer_conn is not None:
            self._checkpointer_conn.close()
            self._checkpointer_conn = None
            self._checkpointer = None


if __name__ == '__main__':
    # CLI 冒烟测试保持一次性、无状态，不写 storage/。
    agent = ReactAgent(enable_memory=False)
    try:
        for event in agent.execute_stream_events(
            "分析一下 order-service 最近1小时的异常情况",
            entrypoint="cli",
        ):
            if event["type"] == "token":
                print(event["content"], end="", flush=True)
            elif event["type"] == "route":
                print(
                    f"\n[路由] intent={event.get('intent')} "
                    f"service={event.get('service_name')} "
                    f"time={event.get('time_range')}",
                    file=sys.stderr,
                    flush=True,
                )
            elif event["type"] == "tool_start":
                print(
                    f"\n[调用工具] {event['name']} {event['args']}",
                    file=sys.stderr,
                    flush=True,
                )
            elif event["type"] == "tool_end":
                print(
                    f"[工具完成] {event['name']}",
                    file=sys.stderr,
                    flush=True,
                )
        print()
    finally:
        flush_traces()
        agent.close()
