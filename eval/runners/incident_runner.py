"""事故级评测运行器：在同一录制回放窗口内调用真实 Agent。"""

from __future__ import annotations

import time
import traceback

from eval.metrics.incident import score_incident
from eval.runners.agent_runner import (
    extract_token_usage,
    extract_tool_calls,
)
from eval.schemas import IncidentCase, IncidentCaseResult
from utils.observability import build_trace_config, new_trace_id
from utils.trace_context import trace_context


class IncidentEvalRunner:
    """一个进程只回放一个 incident；多个窗口请分多次运行。"""

    def __init__(self) -> None:
        # 延迟导入：调用方必须先把 AIOPS_DATA_SOURCE_MODE / AIOPS_REPLAY_INCIDENT
        # 写进环境变量，工具层才会选中对应的回放目录。
        from agent.react_agent import ReactAgent

        self.agent = ReactAgent(enable_memory=False)

    def run_case(
        self,
        case: IncidentCase,
        min_evidence: float = 0.5,
        min_tool_recall: float = 0.5,
    ) -> IncidentCaseResult:
        started = time.perf_counter()
        trace_id = new_trace_id()
        config = build_trace_config(
            trace_id=trace_id,
            run_name=f"incident:{case.id}",
            entrypoint="eval",
            tags=["eval", "incident", *case.tags],
            metadata={
                "case_id": case.id,
                "incident_id": case.incident_id,
                "dataset": "incidents",
                "expected_intent": "incident_analysis",
                "root_cause_service": case.root_cause_service,
                "fault_type": case.fault_type,
            },
            conversation_id=None,
            user_id="eval",
            memory_enabled=False,
        )
        config["recursion_limit"] = self.agent.loop_config.recursion_limit
        try:
            with trace_context(trace_id, "eval", user_id="eval"):
                result = self.agent.agent.invoke(
                    {"messages": [{"role": "user", "content": case.query}]},
                    config=config,
                    context={"report": False},
                )
            latency_ms = (time.perf_counter() - started) * 1000
            answer = self.agent._extract_text(result)
            tool_calls = extract_tool_calls(result)
            input_tokens, output_tokens = extract_token_usage(result)
            state = result if isinstance(result, dict) else {}
            scores = score_incident(
                case,
                answer,
                tool_calls,
                min_evidence=min_evidence,
                min_tool_recall=min_tool_recall,
            )
            return IncidentCaseResult(
                case_id=case.id,
                incident_id=case.incident_id,
                query=case.query,
                tags=case.tags,
                answer=answer,
                tool_calls=tool_calls,
                predicted_intent=state.get("intent"),
                predicted_business_intent=(
                    state.get("pending_intent") or state.get("intent")
                ),
                predicted_action=state.get("action"),
                predicted_slots={
                    key: state.get(key)
                    for key in ("service_name", "time_range", "env", "severity")
                    if state.get(key)
                },
                root_cause_hit=scores["root_cause_hit"],
                fault_type_hit=scores["fault_type_hit"],
                evidence_hits=scores["evidence_hits"],
                evidence_coverage=scores["evidence_coverage"],
                evidence_attribution=scores["evidence_attribution"],
                attributed_evidence_coverage=scores["attributed_evidence_coverage"],
                closure_checks=scores["closure_checks"],
                closure_coverage=scores["closure_coverage"],
                closure_passed=scores["closure_passed"],
                tool_recall=scores["tool_recall"],
                tool_precision=scores["tool_precision"],
                tool_arg_accuracy=scores["tool_arg_accuracy"],
                trajectory=scores["trajectory"],
                forbidden_hit=scores["forbidden_hit"],
                passed=scores["passed"],
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                trace_id=trace_id,
            )
        except Exception as exc:  # noqa: BLE001 - 单条失败不中断整轮
            return IncidentCaseResult(
                case_id=case.id,
                incident_id=case.incident_id,
                query=case.query,
                tags=case.tags,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
                trace_id=trace_id,
            )
