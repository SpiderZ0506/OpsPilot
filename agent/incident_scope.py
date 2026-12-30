"""从当前轮工具记录生成事故调查待办，不新增模型调用。"""

from __future__ import annotations

import json
from typing import Any


def pending_incident_services(state: dict[str, Any]) -> list[str]:
    """拓扑确定调查范围；只有当前轮成功返回聚合数据的服务才算已查询。"""
    messages = state.get("messages") or []
    start = 0
    for index, message in enumerate(messages):
        if getattr(message, "type", None) == "human":
            start = index + 1
    calls: dict[str, dict] = {}
    scope = [state.get("service_name")]
    queried: set[str] = set()
    found_topology = False
    for message in messages[start:]:
        for call in getattr(message, "tool_calls", None) or []:
            calls[call.get("id")] = call
        if getattr(message, "type", None) != "tool":
            continue
        call = calls.get(getattr(message, "tool_call_id", None), {})
        args = call.get("args") or {}
        try:
            payload = json.loads(message.content)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict) or not payload or payload.get("ok") is False:
            continue
        if call.get("name") == "fetch_service_topology" and args.get("service_name") == state.get("service_name"):
            found_topology = True
            for key in ("upstream", "downstream"):
                neighbors = payload.get(key)
                if isinstance(neighbors, list):
                    scope.extend(neighbors)
        elif call.get("name") == "fetch_report_data" and args.get("time_range") == state.get("time_range"):
            if any(payload.get(key) for key in ("metric_summary", "alert_summary", "log_summary")):
                queried.add(args.get("service_name"))
    unique = list(dict.fromkeys(service for service in scope if isinstance(service, str) and service))
    # 大拓扑由模型按证据选择，避免按邻接表顺序盲目取前四个。
    if not found_topology or len(unique) > 4:
        return []
    return [service for service in unique if service not in queried]
