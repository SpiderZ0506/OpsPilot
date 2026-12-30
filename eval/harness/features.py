"""Fixed-size state/action feature encoding for learned Harness policies.

Only observation fields are used (no gold labels, no raw query). Action
features are permutation-equivariant per candidate action, so a policy can
score a variable number of masked actions without service-name one-hots.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from eval.harness.incident_env import CATEGORIES, ToolAction

STATE_DIM = 19
ACTION_DIM = 23
_SERVICE_TOKEN_PATTERN = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)+")


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def unknown_service_tokens(observation: dict[str, Any]) -> set[str]:
    """Hyphenated service-like tokens in visible evidence not yet discovered."""
    discovered = {
        service.lower() for service in observation.get("discovered_services", [])
    }
    evidence = observation.get("evidence") or {}
    tokens: set[str] = set()
    for categories in evidence.values():
        for record in categories.values():
            if not isinstance(record, dict):
                continue
            summary = record.get("summary")
            if summary is None:
                continue
            for token in _SERVICE_TOKEN_PATTERN.findall(str(summary).lower()):
                if token not in discovered:
                    tokens.add(token)
    return tokens


def cross_service_mentions(observation: dict[str, Any]) -> dict[str, int]:
    """Count how often each discovered service is mentioned by *other* evidence."""
    discovered = list(observation.get("discovered_services", []))
    evidence = observation.get("evidence") or {}
    texts_by_source: dict[str, str] = {}
    for service, categories in evidence.items():
        pieces: list[str] = []
        for category in ("alerts", "logs", "changes"):
            record = categories.get(category)
            if not isinstance(record, dict):
                continue
            summary = record.get("summary")
            if summary is not None:
                pieces.append(str(summary))
        texts_by_source[service] = " ".join(pieces).lower()

    mentions: dict[str, int] = {}
    for target in discovered:
        target_lower = target.lower()
        short_lower = target.split("-")[0].lower()
        count = 0
        for source, text in texts_by_source.items():
            if source == target or not text:
                continue
            count += text.count(target_lower)
            if short_lower and short_lower != target_lower:
                count += text.count(short_lower)
        if count:
            mentions[target] = count
    return mentions


def state_features(observation: dict[str, Any]) -> np.ndarray:
    """Encode global episode state from the policy observation."""
    discovered = list(observation.get("discovered_services", []))
    n_services = max(1, len(discovered))
    evidence = observation.get("evidence") or {}
    status = observation.get("query_status") or {}
    signals = observation.get("signals") or {}

    used = int(observation.get("tool_calls_used", 0))
    remaining = int(observation.get("tool_calls_remaining", 0))
    total_budget = max(1, used + remaining)
    budget_used_frac = used / total_budget
    budget_remaining_frac = remaining / total_budget
    cost_norm = _clip01(float(observation.get("cumulative_cost", 0.0)) / 10.0)

    queried_cells = 0
    available_cells = 0
    category_available = {category: 0.0 for category in CATEGORIES}
    topology_queried_any = 0.0
    topology_available_any = 0.0
    for service in discovered:
        row = status.get(service, {})
        for category in CATEGORIES:
            state = row.get(category, "unqueried")
            if state != "unqueried":
                queried_cells += 1
            if state == "available":
                available_cells += 1
                category_available[category] = 1.0
        if row.get("topology", "unqueried") != "unqueried":
            topology_queried_any = 1.0
        if row.get("topology") == "available":
            topology_available_any = 1.0
    # Evidence may include entries for services no longer in discovered? Use discovery only.
    _ = evidence
    unknown_hint_count = len(unknown_service_tokens(observation))

    total_cells = len(discovered) * len(CATEGORIES)
    queried_frac = queried_cells / total_cells if total_cells else 0.0
    available_frac = available_cells / total_cells if total_cells else 0.0

    alerts_critical = 0.0
    alerts_total = 0.0
    services_with_logs = 0
    services_with_changes = 0
    for service in discovered:
        signal = signals.get(service, {})
        alerts_critical += float(signal.get("alerts_critical", 0))
        alerts_total += float(signal.get("alerts_total", 0))
        if signal.get("logs_error_count", 0) > 0:
            services_with_logs += 1
        if signal.get("changes_count", 0) > 0:
            services_with_changes += 1

    features = [
        budget_used_frac,
        budget_remaining_frac,
        cost_norm,
        min(len(discovered), 5) / 5.0,
        1.0 if len(discovered) > 1 else 0.0,
        queried_frac,
        available_frac,
        *[category_available[category] for category in CATEGORIES],
        _clip01(alerts_critical / 5.0),
        _clip01(alerts_total / 10.0),
        services_with_logs / n_services,
        services_with_changes / n_services,
        topology_queried_any,
        topology_available_any,
        _clip01(unknown_hint_count / 3.0),
    ]
    vector = np.asarray(features, dtype=np.float32)
    assert vector.shape == (STATE_DIM,), vector.shape
    return vector


def action_features(
    observation: dict[str, Any],
    actions: list[ToolAction],
) -> np.ndarray:
    """Encode each candidate action for state-action scoring."""
    discovered = list(observation.get("discovered_services", []))
    status = observation.get("query_status") or {}
    signals = observation.get("signals") or {}
    observations_evidence = observation.get("evidence") or {}
    action_costs = observation.get("action_costs") or {}
    start_service = observation.get("start_service")
    mentions = cross_service_mentions(observation)
    unknown_hint = bool(unknown_service_tokens(observation))

    category_available = {category: 0.0 for category in CATEGORIES}
    for service in discovered:
        for category in CATEGORIES:
            record = observations_evidence.get(service, {}).get(category)
            if isinstance(record, dict) and record.get("available"):
                category_available[category] = 1.0
            if status.get(service, {}).get(category) == "available":
                category_available[category] = 1.0

    matrix = np.zeros((len(actions), ACTION_DIM), dtype=np.float32)
    for index, action in enumerate(actions):
        is_stop = 1.0 if action.tool == "stop" else 0.0
        tool_onehot = [
            1.0 if action.tool == category else 0.0 for category in CATEGORIES
        ]
        if action.tool == "stop" or action.service is None:
            matrix[index, 0] = 1.0
            continue

        service = action.service
        signal = signals.get(service, {})
        row = status.get(service, {})
        num_available = sum(1 for value in row.values() if value == "available")
        num_empty = sum(1 for value in row.values() if value == "empty")
        num_unqueried = sum(1 for value in row.values() if value == "unqueried")
        mention_count = int(mentions.get(service, 0))
        log_count = int(signal.get("logs_error_count", 0))

        feature = [
            is_stop,
            *tool_onehot,
            1.0 if service == start_service else 0.0,
            _clip01(float(action_costs.get(action.tool, 0.0)) / 2.0),
            _clip01(float(signal.get("alerts_total", 0)) / 5.0),
            _clip01(float(signal.get("alerts_critical", 0)) / 5.0),
            1.0 if log_count > 0 else 0.0,
            _clip01(math.log1p(log_count) / 8.0),
            1.0 if signal.get("changes_count", 0) > 0 else 0.0,
            1.0 if signal.get("metrics_count", 0) > 0 else 0.0,
            _clip01(float(signal.get("topology_neighbors", 0)) / 4.0),
            _clip01(mention_count / 3.0),
            1.0 if mention_count > 0 else 0.0,
            num_available / len(CATEGORIES),
            num_empty / len(CATEGORIES),
            num_unqueried / len(CATEGORIES),
            1.0 if num_unqueried == len(CATEGORIES) else 0.0,
            category_available.get(action.tool, 0.0),
            1.0 if (action.tool == "topology" and unknown_hint) else 0.0,
        ]
        assert len(feature) == ACTION_DIM, len(feature)
        matrix[index] = np.asarray(feature, dtype=np.float32)
    return matrix


def encode_observation(
    observation: dict[str, Any],
    actions: list[ToolAction],
) -> tuple[np.ndarray, np.ndarray]:
    return state_features(observation), action_features(observation, actions)
