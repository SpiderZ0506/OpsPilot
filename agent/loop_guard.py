"""Agent 单轮循环护栏：工具预算 + 重复调用抑制 + 递归上限配置。

目标（不依赖模型自觉）：
- 每轮用户问题最多执行 ``max_tool_calls`` 次工具；达到预算后，在下一次模型
  调用前移除 tools 并注入一条 ``[LOOP_GUARD]`` 提示，强制基于已有证据收敛；
- 同一轮内同名同参的工具调用只执行第一次，后续返回 ``[LOOP_GUARD]`` ToolMessage；
- ``recursion_limit`` 显式传入图调用 config，作为兜底（LangGraph 默认 25 不具语义）；
- 失败/超时/空数据不在这里硬编码判断：提示词已约定 ``[TOOL_TIMEOUT]`` /
  ``[TOOL_ERROR]`` 时明确说明数据不可用；重复调用抑制会阻止对同一失败调用的重试风暴。

中间件放在子图/legacy 中间件列表的**最后**（最内层）：
外层的 prompt 裁剪先处理原始消息，loop guard 再追加一次性收敛提示，
避免裁剪把当前用户问题裁掉。
"""

from __future__ import annotations

import json
from typing import Any

from langchain.agents.middleware import (
    ModelRequest,
    ToolCallRequest,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from utils.config_handler import agent_conf
from utils.logger_handler import logger

GUARD_SOURCE = "loop_guard"
GUARD_TAG = "[LOOP_GUARD]"
GUARD_BUDGET_MESSAGE = (
    "系统提示：本轮工具调用次数已达上限。请立即基于已有工具结果给出最终结论；"
    "如果关键数据不可用，明确说明“当前数据不可用”，不要编造，也不要再调用工具。"
)
GUARD_BUDGET_TOOL_MESSAGE = (
    "[LOOP_GUARD] 本轮工具调用已达上限，本次调用未执行。"
    "请基于已有证据给出结论；数据不足时明确说明。"
)
GUARD_DUPLICATE_MESSAGE = (
    "[LOOP_GUARD] 相同参数的工具调用已执行过，请直接使用已有结果，不要重复调用。"
)


class AgentLoopConfig(BaseModel):
    """``config/agent.yml`` 的 ``agent_loop`` 段。"""

    enabled: bool = True
    recursion_limit: int = Field(default=30, ge=1)
    max_tool_calls: int = Field(default=8, ge=1)
    suppress_duplicate_tool_calls: bool = True

    @classmethod
    def from_config(cls, conf: dict[str, Any] | None = None) -> "AgentLoopConfig":
        source = conf if conf is not None else agent_conf
        section = source.get("agent_loop", {}) if isinstance(source, dict) else {}
        if not isinstance(section, dict):
            section = {}
        payload = {
            key: value
            for key, value in section.items()
            if key in cls.model_fields
        }
        return cls(**payload)


def _messages(state: Any) -> list[BaseMessage]:
    if isinstance(state, dict):
        messages = state.get("messages") or []
    else:
        messages = getattr(state, "messages", None) or []
    return list(messages or [])


def _is_real_user(message: Any) -> bool:
    """排除摘要/护栏注入的 HumanMessage，只认真实用户问题。"""
    if isinstance(message, HumanMessage):
        source = message.additional_kwargs.get("lc_source")
        return source not in ("summarization", GUARD_SOURCE)
    if isinstance(message, dict):
        role = message.get("role") or message.get("type")
        if role in ("user", "human"):
            kwargs = message.get("additional_kwargs") or {}
            return kwargs.get("lc_source") not in ("summarization", GUARD_SOURCE)
    return False


def last_real_user_index(messages: list[Any]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if _is_real_user(messages[index]):
            return index
    return 0


def _tool_calls(message: Any) -> list[dict]:
    calls = getattr(message, "tool_calls", None) or []
    return [call for call in calls if isinstance(call, dict)]


def count_turn_tool_calls(messages: list[Any]) -> int:
    """统计当前用户轮（最近一条真实 HumanMessage 之后）的工具调用数。"""
    start = last_real_user_index(messages)
    return sum(len(_tool_calls(message)) for message in messages[start:])


def _canonical_args(args: Any) -> str:
    try:
        return json.dumps(
            args or {},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    except (TypeError, ValueError):
        return str(args or {})


def _call_key(call: dict) -> tuple[str, str]:
    return (
        str(call.get("name") or ""),
        _canonical_args(call.get("args")),
    )


def _call_id(call: dict) -> str:
    return str(call.get("id") or "")


def _current_message_index(messages: list[Any], call_id: str) -> int | None:
    if not call_id:
        return None
    for index in range(len(messages) - 1, -1, -1):
        for call in _tool_calls(messages[index]):
            if _call_id(call) == call_id:
                return index
    return None


def _calls_between(
    messages: list[Any],
    start: int,
    stop: int,
) -> list[dict]:
    calls: list[dict] = []
    for message in messages[start:stop]:
        calls.extend(_tool_calls(message))
    return calls


def find_duplicate_tool_call(
    messages: list[Any],
    tool_call: dict,
) -> dict | None:
    """找当前轮中较早的“同名同参”调用；同一 AI 消息内的并行调用不算重复。"""
    call_id = _call_id(tool_call)
    start = last_real_user_index(messages)
    current_index = _current_message_index(messages, call_id)
    stop = current_index if current_index is not None else len(messages)
    key = _call_key(tool_call)
    for call in _calls_between(messages, start, stop):
        if _call_key(call) == key:
            return call
    return None


def tool_call_position(
    messages: list[Any],
    tool_call: dict,
) -> tuple[int, int] | None:
    """返回 (当前 AI 消息之前已调用的工具数, 当前调用在本批中的下标)。"""
    call_id = _call_id(tool_call)
    if not call_id:
        return None
    start = last_real_user_index(messages)
    current_index = _current_message_index(messages, call_id)
    if current_index is None:
        return None
    previous = len(_calls_between(messages, start, current_index))
    for index, call in enumerate(_tool_calls(messages[current_index])):
        if _call_id(call) == call_id:
            return previous, index
    return None


def build_loop_guard_model_middleware(config: AgentLoopConfig):
    """构造模型调用护栏；``None`` 表示不启用。"""
    if not config.enabled:
        return None

    @wrap_model_call
    def loop_guard_model_call(request: ModelRequest, handler):
        # 优先用未裁剪的 state 统计；prompt 裁剪可能丢掉当前轮的中间工具调用。
        state_messages = _messages(getattr(request, "state", None))
        messages = state_messages or list(request.messages or [])
        count = count_turn_tool_calls(messages)
        if count < config.max_tool_calls:
            return handler(request)

        logger.warning(
            "[loop_guard] tool budget reached count=%s max=%s; "
            "removing tools and forcing final answer",
            count,
            config.max_tool_calls,
        )
        guard = HumanMessage(
            content=GUARD_BUDGET_MESSAGE,
            additional_kwargs={"lc_source": GUARD_SOURCE},
        )
        guarded = request.override(
            messages=[*messages, guard],
            tools=[],
        )
        return handler(guarded)

    return loop_guard_model_call


def build_loop_guard_tool_middleware(config: AgentLoopConfig):
    """构造工具执行护栏；``None`` 表示不启用。"""
    if not config.enabled:
        return None

    @wrap_tool_call
    def loop_guard_tool_call(request: ToolCallRequest, handler):
        tool_call = getattr(request, "tool_call", None)
        if not isinstance(tool_call, dict):
            return handler(request)

        call_id = _call_id(tool_call)
        if not call_id:
            # 没有 id 时无法构造匹配的 ToolMessage，交给原链路处理。
            return handler(request)

        messages = _messages(getattr(request, "state", None))
        position = tool_call_position(messages, tool_call)
        if (
            position is not None
            and position[0] + position[1] >= config.max_tool_calls
        ):
            name = str(tool_call.get("name") or "unknown_tool")
            logger.warning(
                "[loop_guard] tool budget exceeded name=%s "
                "previous=%s index=%s max=%s",
                name,
                position[0],
                position[1],
                config.max_tool_calls,
            )
            return ToolMessage(
                content=GUARD_BUDGET_TOOL_MESSAGE,
                tool_call_id=call_id,
                name=name,
            )

        if config.suppress_duplicate_tool_calls:
            duplicate = find_duplicate_tool_call(messages, tool_call)
            if duplicate is not None:
                name = str(tool_call.get("name") or "unknown_tool")
                logger.warning(
                    "[loop_guard] duplicate tool call suppressed name=%s args=%s",
                    name,
                    _canonical_args(tool_call.get("args")),
                )
                return ToolMessage(
                    content=GUARD_DUPLICATE_MESSAGE,
                    tool_call_id=call_id,
                    name=name,
                )

        return handler(request)

    return loop_guard_tool_call
