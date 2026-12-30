"""调查覆盖提示的回归测试；无需模型和 LangChain。"""

import json
from types import SimpleNamespace

from agent.incident_scope import pending_incident_services


def exchange(name, service, payload, time_range="最近1小时"):
    call_id = f"{name}:{service}"
    return [
        SimpleNamespace(type="ai", tool_calls=[{
            "id": call_id, "name": name,
            "args": {"service_name": service, "time_range": time_range},
        }]),
        SimpleNamespace(type="tool", tool_call_id=call_id, content=json.dumps(payload)),
    ]


def state_with_scope():
    return {
        "service_name": "order-service", "time_range": "最近1小时",
        "messages": [SimpleNamespace(type="human"), *exchange(
            "fetch_service_topology", "order-service",
            {"upstream": ["gateway-service"], "downstream": ["payment-service", "inventory-service"]},
        )],
    }


def test_pending_services_include_upstream_and_control():
    state = state_with_scope()
    for service in ("order-service", "payment-service", "inventory-service"):
        state["messages"] += exchange("fetch_report_data", service, {"metric_summary": {"value": 0.1}})
    assert pending_incident_services(state) == ["gateway-service"]
    state["messages"] += exchange("fetch_report_data", "gateway-service", {"metric_summary": {"value": 0.2}})
    assert pending_incident_services(state) == []


def test_empty_failed_or_wrong_window_does_not_complete_service():
    for payload, window in (({}, "最近1小时"), ({"ok": False}, "最近1小时"), ({"metric_summary": {"value": 1}}, "今天")):
        state = state_with_scope()
        state["messages"] += exchange("fetch_report_data", "order-service", payload, window)
        assert "order-service" in pending_incident_services(state)


def test_scope_does_not_leak_across_user_turns():
    state = state_with_scope()
    state["messages"].append(SimpleNamespace(type="human"))
    assert pending_incident_services(state) == []


def test_large_scope_is_left_to_evidence_based_selection():
    state = state_with_scope()
    state["messages"] += exchange("fetch_service_topology", "order-service", {"upstream": ["extra-service"]})
    assert pending_incident_services(state) == []


def main() -> int:
    tests = [
        test_pending_services_include_upstream_and_control,
        test_empty_failed_or_wrong_window_does_not_complete_service,
        test_scope_does_not_leak_across_user_turns,
        test_large_scope_is_left_to_evidence_based_selection,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"[agent.tests.test_incident_scope] {len(tests)} 项自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
