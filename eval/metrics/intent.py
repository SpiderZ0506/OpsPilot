"""意图指标。

当前 Agent 还没有显式 Router，这里先用“实际调用了哪些工具”做基线代理。
加入 Router 后，应改为直接读取 Router 的结构化输出。
"""

from __future__ import annotations

from eval.schemas import ToolCallRecord

REPORT_TOOLS = {"fill_context_for_report", "fetch_report_data"}
INCIDENT_TOOLS = {
    "fetch_alert_data",
    "fetch_metric_data",
    "fetch_log_summary",
    "fetch_service_topology",
}
RAG_TOOLS = {"rag_summarize"}


def infer_intent_from_tools(tool_calls: list[ToolCallRecord]) -> str | None:
    """根据工具调用推断意图（baseline proxy，不代表真实路由精度）。"""
    names = {call.name for call in tool_calls}

    if names & REPORT_TOOLS:
        return "report_generation"
    if names == {"fetch_service_topology"}:
        return "topology_impact"
    if names & INCIDENT_TOOLS:
        return "incident_analysis"
    if names & RAG_TOOLS:
        return "knowledge_qa"
    if not names:
        return "out_of_scope"
    return None
