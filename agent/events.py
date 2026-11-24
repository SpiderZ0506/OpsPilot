"""LangGraph 流式事件适配。

把父图 + 子图的 ``messages`` / ``updates`` 输出统一成项目已有的四类事件：

- ``token`` / ``tool_start`` / ``tool_end`` / ``final``（可选 ``usage``）
- 以及新增的 ``route``（意图/槽位识别结果）

注意：LangGraph 在 ``stream_mode=["messages","updates"], subgraphs=True``
时返回 3-tuple ``(namespace, mode, payload)``；legacy 图可能返回 2-tuple。
本模块同时兼容两种形状。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, ToolMessage

from utils.logger_handler import logger


MAX_SOURCES = 10
MAX_SOURCE_TEXT_CHARS = 200

_SOURCES_HEADER_RE = re.compile(
    r"(?:^|\n)[ \t]*参考资料[ \t]*[:：][ \t]*\n"
)
_SOURCE_LINE_RE = re.compile(
    r"^[ \t]*(?P<indices>(?:\[\s*\d{1,2}\s*\][、,，]?[ \t]*)+)"
    r"(?P<body>.+?)[ \t]*（(?P<file>[^（）\n]+)）[ \t]*$"
)
_SOURCE_INDEX_RE = re.compile(r"\[\s*(\d{1,2})\s*\]")


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for block in content:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                texts.append(str(block["text"]))
        return "".join(texts)
    return "" if content is None else str(content)


def parse_rag_sources(content: str) -> list[dict]:
    """解析 ``rag_summarize`` 结果末尾的 ``参考资料：`` 块。

    只接受最后一处标题之后、且每个非空行都符合
    ``[n]、[m] Title / Section（file）`` 的块；任何一行不匹配就返回 []，
    避免把模型正文里的“参考资料：”误判为来源。
    """
    text = content_to_text(content)
    headers = list(_SOURCES_HEADER_RE.finditer(text))
    if not headers:
        return []

    body = text[headers[-1].end():]
    entries: list[dict] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        match = _SOURCE_LINE_RE.match(line)
        if not match:
            return []

        indices = sorted(
            {
                int(value)
                for value in _SOURCE_INDEX_RE.findall(
                    match.group("indices")
                )
                if 1 <= int(value) <= 99
            }
        )
        if not indices:
            return []

        raw_body = match.group("body").strip()
        title, separator, section = raw_body.partition(" / ")
        if not separator:
            section = ""
        title = title.strip()[:MAX_SOURCE_TEXT_CHARS]
        if not title:
            return []
        entries.append(
            {
                "indices": indices,
                "title": title,
                "section": section.strip()[:MAX_SOURCE_TEXT_CHARS],
                "file": match.group("file").strip()[
                    :MAX_SOURCE_TEXT_CHARS
                ],
            }
        )

    if not entries:
        return []

    merged: dict[tuple[str, str, str], dict] = {}
    for entry in entries:
        key = (entry["title"], entry["section"], entry["file"])
        if key not in merged:
            merged[key] = {
                **entry,
                "indices": list(entry["indices"]),
            }
        else:
            merged[key]["indices"] = sorted(
                set(merged[key]["indices"]) | set(entry["indices"])
            )
    return list(merged.values())[:MAX_SOURCES]


def normalize_stream_item(
    item: Any,
) -> tuple[tuple[str, ...], str, Any] | None:
    """把 2-tuple / 3-tuple 统一成 (namespace, mode, payload)。"""
    if not isinstance(item, tuple):
        return None
    if len(item) == 3 and isinstance(item[1], str):
        namespace = item[0] if isinstance(item[0], tuple) else ()
        return namespace, item[1], item[2]
    if len(item) == 2 and isinstance(item[0], str):
        return (), item[0], item[1]
    return None


def namespace_node(namespace: tuple[str, ...]) -> str:
    """从 ('knowledge_qa:<task-id>',) 中恢复 'knowledge_qa'。"""
    if not namespace:
        return ""
    return str(namespace[0]).split(":", 1)[0]


def last_ai_text(messages: list[AnyMessage]) -> str:
    for message in reversed(messages or []):
        if not isinstance(message, AIMessage):
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = content_to_text(getattr(message, "content", ""))
        if text.strip():
            return text
    return ""


def _tool_call_key(name: str, args: dict, call_id: str | None) -> str:
    if call_id:
        return f"id:{call_id}"
    return f"sig:{name}:{json.dumps(args, ensure_ascii=False, sort_keys=True)}"


def _route_payload(update: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "route",
        "intent": update.get("intent"),
        "pending_intent": update.get("pending_intent"),
        "action": update.get("action"),
        "confidence": update.get("confidence"),
        "service_name": update.get("service_name"),
        "time_range": update.get("time_range"),
        "missing_slots": update.get("missing_slots") or [],
        "route_source": update.get("route_source"),
    }


def iter_agent_events(
    graph,
    input_dict: dict[str, Any],
    config: dict[str, Any],
    context: dict[str, Any],
    *,
    memory_enabled: bool,
    state_config: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """把 compiled graph 的 stream 转成项目事件。"""
    streamed_text = "" # 真正的流式文本（token 累加）
    fallback_text = "" # 非流式的整段文本（最终回答兜底）
    route_emitted = False # route 事件只发一次
    seen_tool_calls: set[str] = set() # 工具调用去重
    seen_tool_results: set[str] = set() #工具结果去重
    usage_input = 0 # token 用量累加
    usage_output = 0

    stream = graph.stream(
        input_dict,
        config=config,
        context=context,
        stream_mode=["messages", "updates"],
        subgraphs=True,
    )

    for raw_item in stream:
        normalized = normalize_stream_item(raw_item)
        if normalized is None:
            continue
        namespace, mode, payload = normalized

        if mode == "messages":
            if not isinstance(payload, tuple) or len(payload) != 2:
                continue
            chunk, metadata = payload
            if not isinstance(chunk, AIMessageChunk):
                continue
            if not isinstance(metadata, dict):
                continue
            # 只接受 create_agent 子图 model 节点的 token；过滤 router/RAG chain
            if metadata.get("langgraph_node") != "model":
                continue
            usage = getattr(chunk, "usage_metadata", None)
            if isinstance(usage, dict):
                usage_input += int(usage.get("input_tokens", 0) or 0)
                usage_output += int(usage.get("output_tokens", 0) or 0)
            if getattr(chunk, "tool_call_chunks", None):
                continue
            text = content_to_text(getattr(chunk, "content", ""))
            if text:
                streamed_text += text
                yield {"type": "token", "content": text}
            continue

        if mode != "updates" or not isinstance(payload, dict):
            continue

        is_root = not namespace
        for node, update in payload.items():
            if not isinstance(update, dict):
                continue

            if is_root and node == "route_intent":
                if not route_emitted:
                    route_emitted = True
                    yield _route_payload(update)
                continue

            if node == "model":
                for message in update.get("messages", []) or []:
                    if not isinstance(message, AIMessage):
                        continue
                    for call in getattr(message, "tool_calls", None) or []:
                        name = str(call.get("name", "unknown_tool"))
                        args = call.get("args", {}) or {}
                        key = _tool_call_key(name, args, call.get("id"))
                        if key in seen_tool_calls:
                            continue
                        seen_tool_calls.add(key)
                        yield {
                            "type": "tool_start",
                            "name": name,
                            "args": args,
                        }
                    if not getattr(message, "tool_calls", None):
                        text = content_to_text(getattr(message, "content", ""))
                        if text.strip():
                            fallback_text = text
                continue

            if node == "tools":
                for message in update.get("messages", []) or []:
                    if not isinstance(message, ToolMessage):
                        continue
                    call_id = getattr(message, "tool_call_id", None)
                    name = getattr(message, "name", None) or "unknown_tool"
                    content = content_to_text(getattr(message, "content", ""))
                    key = f"id:{call_id}" if call_id else f"sig:{name}:{content}"
                    if key in seen_tool_results:
                        continue
                    seen_tool_results.add(key)
                    skipped = content.startswith("[LOOP_GUARD]")
                    failed_marker = content.startswith(
                        ("[TOOL_TIMEOUT]", "[TOOL_ERROR]")
                    )
                    ok = (
                        getattr(message, "status", None) != "error"
                        and not skipped
                        and not failed_marker
                    )
                    event = {
                        "type": "tool_end",
                        "name": name,
                        "ok": ok,
                    }
                    if skipped:
                        event["skipped"] = True
                    if name == "rag_summarize" and ok:
                        sources = parse_rag_sources(content)
                        if sources:
                            event["sources"] = sources
                    yield event
                continue

            if is_root and node in ("clarify", "out_of_scope"):
                for message in update.get("messages", []) or []:
                    if isinstance(message, AIMessage):
                        text = content_to_text(getattr(message, "content", ""))
                        if text.strip():
                            fallback_text = text

    # 最终文本：优先从 checkpointer 读父图最终状态；否则用 update/stream fallback
    final_text = fallback_text or streamed_text
    if memory_enabled and state_config is not None:
        try:
            snapshot = graph.get_state(state_config)
            state_text = last_ai_text(snapshot.values.get("messages", []))
            if state_text:
                final_text = state_text
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[events] get_state 失败，使用 stream fallback：{exc}")

    if not streamed_text and final_text:
        # streaming=false 或没有逐 token 输出时，补发完整文本
        yield {"type": "token", "content": final_text}

    final_event: dict[str, Any] = {"type": "final", "content": final_text}
    if usage_input or usage_output:
        final_event["usage"] = {
            "input_tokens": usage_input,
            "output_tokens": usage_output,
        }
    yield final_event
