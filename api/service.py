"""FastAPI 服务层。

复用现有的 ``ReactAgent`` 与 ``ConversationStore``，不修改 Agent / Streamlit 核心：

- Agent 使用 ``enable_memory=True``，``thread_id`` 就是会话 id；
- 用户消息在开始流式前落库，assistant 消息在 final 后落库；
- 客户端断开时，``finally`` 会尽量保存已生成的部分回答。
"""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import TYPE_CHECKING

from api.schemas import ChatRequest
from api.sse import sse_event
from api.runs import RunStore
from utils.logger_handler import logger
from utils.observability import new_trace_id
from utils.trace_context import trace_context

if TYPE_CHECKING:
    from agent.memory import ConversationStore
    from agent.react_agent import ReactAgent


class ConversationNotFound(ValueError):
    """请求里指定的会话不存在。"""


@lru_cache(maxsize=1)
def get_store() -> "ConversationStore":
    # 延迟导入，避免只导入 API 模块时就加载模型/数据库
    from agent.memory import ConversationStore

    return ConversationStore()


@lru_cache(maxsize=1)
def get_agent() -> "ReactAgent":
    # 延迟导入，避免测试或只读端点触发模型加载
    from agent.react_agent import ReactAgent

    return ReactAgent(enable_memory=True)


@lru_cache(maxsize=1)
def get_run_store() -> RunStore | None:
    """Return the PostgreSQL run store when DATABASE_URL is configured."""
    if not os.getenv("DATABASE_URL", "").strip():
        return None
    return RunStore()


def close_singletons() -> None:
    """关闭进程级单例；未初始化时不做任何事。"""
    if get_run_store.cache_info().currsize:
        try:
            run_store = get_run_store()
            if run_store is not None:
                run_store.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[api] 关闭任务库失败：{exc}")
        finally:
            get_run_store.cache_clear()

    if hasattr(get_agent, "cache_info") and get_agent.cache_info().currsize:
        try:
            get_agent().close()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[api] 关闭 Agent 失败：{exc}")

    if hasattr(get_store, "cache_info") and get_store.cache_info().currsize:
        try:
            get_store().close()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[api] 关闭会话库失败：{exc}")


def build_title(prompt: str) -> str:
    title = prompt.strip().replace("\n", " ")
    if not title:
        return "新对话"
    return title[:22] + ("..." if len(title) > 22 else "")


def prepare_conversation(
    request: ChatRequest,
    owner_id: str,
    new_conversation_id: str | None = None,
) -> str:
    """校验/创建会话，并写入用户消息。返回 conversation_id。"""
    store = get_store()
    conversation_id = (request.conversation_id or "").strip()

    if conversation_id:
        if not store.conversation_exists(conversation_id, owner_id=owner_id):
            raise ConversationNotFound(conversation_id)
        store.add_message(
            conversation_id, "user", request.message, owner_id=owner_id
        )
        return conversation_id

    conversation_id = new_conversation_id or str(uuid.uuid4())
    store.create_with_first_message(
        conversation_id,
        build_title(request.message),
        request.message,
        owner_id=owner_id,
    )
    return conversation_id


def _save_assistant(
    store: "ConversationStore",
    conversation_id: str,
    content: str,
    owner_id: str,
) -> bool:
    try:
        store.add_message(
            conversation_id, "assistant", content, owner_id=owner_id
        )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error(
            f"[api] 保存 assistant 消息失败 conversation={conversation_id}：{exc}",
            exc_info=True,
        )
        return False


async def stream_chat(
    request: ChatRequest,
    conversation_id: str,
    authenticated_user_id: str,
) -> AsyncIterator[str]:
    """把 ReactAgent 的事件流转成 SSE 帧。

    注意：``execute_stream_events`` 是同步生成器，且内部使用 ``trace_context``
    设置 contextvars。Starlette 的同步迭代器会在线程池里逐次 ``next()``，
    导致 contextvars token 跨上下文失效；因此这里用一个后台线程完整跑完
    生成器，再通过 ``asyncio.Queue`` 把事件桥接回事件循环。
    """
    store = get_store()
    trace_id = new_trace_id()
    # Identity is derived only from the validated server-side bearer token.
    user_id = authenticated_user_id

    yield sse_event(
        "meta",
        {
            "conversation_id": conversation_id,
            "trace_id": trace_id,
            "user_id": user_id,
        },
    )

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict | None]] = asyncio.Queue()
    cancelled = threading.Event()

    def emit(kind: str, payload: dict | None = None) -> None:
        if cancelled.is_set():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))
        except RuntimeError:
            # 事件循环已关闭（客户端断开/服务退出）
            cancelled.set()

    def worker() -> None:
        full_response = ""
        saved = False
        try:
            agent = get_agent()
            with trace_context(trace_id, conversation_id, user_id):
                for event in agent.execute_stream_events(
                    request.message,
                    thread_id=conversation_id,
                    entrypoint="api",
                    trace_id=trace_id,
                    user_id=user_id,
                    tags=["api", "sse"],
                    metadata={
                        **request.metadata,
                        "user_id": user_id,
                        "conversation_id": conversation_id,
                        "thread_id": conversation_id,
                        "trace_id": trace_id,
                        "entrypoint": "api",
                    },
                ):
                    event_type = event.get("type")
                    if event_type == "token":
                        full_response += event.get("content", "")
                    elif event_type == "final" and event.get("content"):
                        full_response = event["content"]
                    emit("event", event)

            if not full_response.strip():
                full_response = "（模型未返回文本，请重试或查看日志）"

            saved = _save_assistant(store, conversation_id, full_response, user_id)
            emit(
                "done",
                {
                    "conversation_id": conversation_id,
                    "trace_id": trace_id,
                },
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                f"[api] 流式对话失败 conversation={conversation_id}：{exc}",
                exc_info=True,
            )
            error_text = f"系统运行出错：{type(exc).__name__}: {exc}"
            saved = _save_assistant(store, conversation_id, error_text, user_id)
            emit("error", {"message": error_text})
            emit(
                "done",
                {
                    "conversation_id": conversation_id,
                    "trace_id": trace_id,
                },
            )
        finally:
            # 客户端断开（GeneratorExit）时尽量保存已生成的内容
            if not saved and full_response.strip():
                _save_assistant(store, conversation_id, full_response, user_id)
            emit("worker_done")

    thread = threading.Thread(
        target=worker,
        name=f"api-chat-{conversation_id[:8]}",
        daemon=True,
    )
    thread.start()

    try:
        while True:
            kind, payload = await queue.get()
            if kind == "worker_done":
                break

            if kind == "event":
                event = payload or {}
                event_type = event.get("type")
                if event_type == "token":
                    yield sse_event(
                        "token",
                        {"content": event.get("content", "")},
                    )
                elif event_type == "tool_start":
                    yield sse_event(
                        "tool_start",
                        {
                            "name": event.get("name", "unknown_tool"),
                            "args": event.get("args", {}),
                        },
                    )
                elif event_type == "tool_end":
                    yield sse_event(
                        "tool_end",
                        {
                            "name": event.get("name", "unknown_tool"),
                            "ok": bool(event.get("ok", False)),
                        },
                    )
                elif event_type == "route":
                    yield sse_event(
                        "route",
                        {
                            key: value
                            for key, value in event.items()
                            if key != "type"
                        },
                    )
                elif event_type == "final":
                    yield sse_event(
                        "final",
                        {"content": event.get("content", "")},
                    )
            elif kind == "error":
                yield sse_event("error", payload or {})
            elif kind == "done":
                yield sse_event("done", payload or {})
    finally:
        cancelled.set()
