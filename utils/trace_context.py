"""请求级 trace 上下文（contextvars）。

LangGraph 用 ``contextvars.copy_context()`` 提交工具任务，因此这里
设置的值会传播到工具执行线程的日志里。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")
conversation_id_var: ContextVar[str] = ContextVar("conversation_id", default="-")
user_id_var: ContextVar[str] = ContextVar("user_id", default="local")


@contextmanager
def trace_context(
    trace_id: str | None = None,
    conversation_id: str | None = None,
    user_id: str | None = None,
) -> Iterator[None]:
    """设置 trace 上下文，退出时恢复原值。"""
    tokens = []
    if trace_id is not None:
        tokens.append((trace_id_var, trace_id_var.set(str(trace_id))))
    if conversation_id is not None:
        tokens.append(
            (conversation_id_var, conversation_id_var.set(str(conversation_id)))
        )
    if user_id is not None:
        tokens.append((user_id_var, user_id_var.set(str(user_id))))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def get_trace_context() -> dict[str, str]:
    return {
        "trace_id": trace_id_var.get(),
        "conversation_id": conversation_id_var.get(),
        "user_id": user_id_var.get(),
    }
