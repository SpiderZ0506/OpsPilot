"""Agent 用例运行器：调用真实 Agent，提取答案、工具轨迹与 token 用量。"""

from __future__ import annotations

import json
import time
import traceback
from typing import Any

from eval.metrics.intent import infer_intent_from_tools
from eval.schemas import CaseResult, EvalCase, ToolCallRecord
from utils.observability import build_trace_config, new_trace_id
from utils.trace_context import trace_context


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )
    return str(content)


def extract_tool_calls(result: dict) -> list[ToolCallRecord]:
    """从 Agent 返回的 messages 中提取工具调用，并配对工具结果。"""
    messages = result.get("messages", []) if isinstance(result, dict) else []
    records: list[ToolCallRecord] = []
    by_id: dict[str, ToolCallRecord] = {}
    seen: set[tuple[str, str, str | None]] = set()

    def append(name: str, args: dict, call_id: str | None) -> ToolCallRecord:
        key = (name, json.dumps(args, ensure_ascii=False, sort_keys=True), call_id)
        if key in seen:
            return by_id.get(call_id or "", ToolCallRecord(name=name, args=args, call_id=call_id))
        seen.add(key)
        record = ToolCallRecord(name=name, args=args or {}, call_id=call_id)
        records.append(record)
        if call_id:
            by_id[call_id] = record
        return record

    for message in messages:
        # LangChain 标准 tool_calls 字段
        for call in getattr(message, "tool_calls", None) or []:
            if not isinstance(call, dict):
                continue
            append(
                str(call.get("name", "unknown")),
                call.get("args", {}) or {},
                call.get("id"),
            )

        # 兼容部分模型/网关写入 additional_kwargs 的 OpenAI 格式
        additional = getattr(message, "additional_kwargs", {}) or {}
        for call in additional.get("tool_calls", []) or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function", {}) if isinstance(call, dict) else {}
            raw_args = function.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            append(
                str(function.get("name", "unknown")),
                args or {},
                call.get("id"),
            )

        # 工具执行结果
        is_tool_message = (
            getattr(message, "type", "") == "tool"
            or message.__class__.__name__ == "ToolMessage"
        )
        if is_tool_message:
            call_id = getattr(message, "tool_call_id", None)
            if call_id and call_id in by_id:
                by_id[call_id].result = _content_to_text(
                    getattr(message, "content", "")
                )

    return records


def extract_token_usage(result: dict) -> tuple[int, int]:
    messages = result.get("messages", []) if isinstance(result, dict) else []
    input_tokens = 0
    output_tokens = 0
    for message in messages:
        usage = getattr(message, "usage_metadata", None)
        if not usage:
            continue
        input_tokens += int(usage.get("input_tokens", 0) or 0)
        output_tokens += int(usage.get("output_tokens", 0) or 0)
    return input_tokens, output_tokens


class AgentEvalRunner:
    """复用同一个 Agent 实例，逐条执行评测用例。"""

    def __init__(
        self,
        router_enabled: bool | None = None,
        loop_max_tool_calls: int | None = None,
    ) -> None:
        from agent.loop_guard import AgentLoopConfig
        from agent.react_agent import ReactAgent

        loop_config = None
        if loop_max_tool_calls is not None:
            loop_config = AgentLoopConfig(max_tool_calls=loop_max_tool_calls)

        # 评测用例之间必须隔离：不启用 checkpointer，不写用户会话库。
        self.agent = ReactAgent(
            enable_memory=False,
            router_enabled=router_enabled,
            agent_loop_config=loop_config,
        )

    def run_case(self, case: EvalCase) -> CaseResult:
        started = time.perf_counter()
        trace_id = new_trace_id()
        config = build_trace_config(
            trace_id=trace_id,
            run_name=f"eval:{case.id}",
            entrypoint="eval",
            tags=["eval", *case.tags],
            metadata={
                "case_id": case.id,
                "expected_intent": case.expected_intent,
                "difficulty": case.difficulty,
                "dataset": "golden",
            },
            conversation_id=None,
            user_id="eval",
            memory_enabled=False,
        )
        config["recursion_limit"] = self.agent.loop_config.recursion_limit

        from agent.tools.resilience import clear_tool_faults, set_tool_faults

        set_tool_faults(case.tool_faults)
        try:
            # 直接调用底层 compiled agent，兼容 ReactAgent 不提供 invoke() 包装的情况
            with trace_context(trace_id, "eval", user_id="eval"):
                result = self.agent.agent.invoke(
                    {"messages": [{"role": "user", "content": case.input}]},
                    config=config,
                    context={"report": False},
                )
            latency_ms = (time.perf_counter() - started) * 1000
            tool_calls = extract_tool_calls(result)
            input_tokens, output_tokens = extract_token_usage(result)
            state = result if isinstance(result, dict) else {}
            messages = state.get("messages", []) if isinstance(state, dict) else []
            tool_call_rounds = sum(
                1
                for message in messages
                if getattr(message, "tool_calls", None)
            )
            intent_proxy = infer_intent_from_tools(tool_calls)
            router_intent = state.get("intent")
            if router_intent:
                predicted_intent = router_intent
                intent_source = "router"
            else:
                predicted_intent = intent_proxy
                intent_source = "tool_proxy"
            predicted_slots = {
                key: state.get(key)
                for key in ("service_name", "time_range", "env", "severity")
                if state.get(key)
            }
            return CaseResult(
                case_id=case.id,
                input=case.input,
                tags=case.tags,
                answer=self.agent._extract_text(result),
                tool_calls=tool_calls,
                predicted_intent=predicted_intent,
                predicted_business_intent=(
                    state.get("pending_intent") or router_intent
                ),
                predicted_action=state.get("action"),
                predicted_slots=predicted_slots,
                predicted_missing_slots=state.get("missing_slots") or [],
                router_confidence=state.get("confidence"),
                intent_proxy=intent_proxy,
                intent_source=intent_source,
                expected_intent=case.expected_intent,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tool_call_rounds=tool_call_rounds,
                trace_id=trace_id,
            )
        except Exception as exc:  # noqa: BLE001 - 单条失败不应中断整轮评测
            return CaseResult(
                case_id=case.id,
                input=case.input,
                tags=case.tags,
                expected_intent=case.expected_intent,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
                trace_id=trace_id,
            )
        finally:
            clear_tool_faults()
