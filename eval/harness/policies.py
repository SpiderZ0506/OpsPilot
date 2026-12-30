"""Non-learning policies and an exact planner for tool-selection experiments."""

from __future__ import annotations

from collections import deque
from random import Random
from typing import Protocol

from eval.harness.incident_env import (
    CATEGORIES,
    IncidentEpisode,
    IncidentToolEnv,
    ToolAction,
)


class ToolPolicy(Protocol):
    name: str

    def choose(self, observation: dict, actions: list[ToolAction]) -> ToolAction:
        ...


class FixedOrderPolicy:
    """Simple deterministic baseline: inspect evidence types in a fixed order."""

    name = "fixed_order"
    order = ("alerts", "metrics", "logs", "changes", "topology", "stop")

    def choose(self, observation: dict, actions: list[ToolAction]) -> ToolAction:
        if not actions:
            raise ValueError("No actions are available")
        for tool in self.order:
            candidate = next((action for action in actions if action.tool == tool), None)
            if candidate is not None:
                return candidate
        return actions[0]


class StartServiceSweepPolicy:
    """Legacy reward v1 style baseline: only sweep tools on the start service."""

    name = "start_service_sweep"
    order = ("alerts", "metrics", "logs", "changes", "topology")

    def choose(self, observation: dict, actions: list[ToolAction]) -> ToolAction:
        if not actions:
            raise ValueError("No actions are available")
        start_service = observation.get("start_service")
        for tool in self.order:
            candidate = next(
                (
                    action
                    for action in actions
                    if action.tool == tool and action.service == start_service
                ),
                None,
            )
            if candidate is not None:
                return candidate
        stop = next((action for action in actions if action.tool == "stop"), None)
        if stop is not None:
            return stop
        return actions[0]


class RandomPolicy:
    """Seeded random baseline over masked actions."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._rng = Random(seed)

    def choose(self, observation: dict, actions: list[ToolAction]) -> ToolAction:
        if not actions:
            raise ValueError("No actions are available")
        return actions[self._rng.randrange(len(actions))]


class TopologyFirstPolicy:
    """Heuristic baseline: discover topology, probe alerts, then follow linked services.

    This approximates a human first-pass workflow using only observation fields
    (no gold labels): topology first, then alerts on the start service, then
    prioritize services mentioned by other services' evidence and services with
    stronger anomaly signals.
    """

    name = "topology_first"
    category_priority = {
        "logs": 4.0,
        "changes": 3.5,
        "metrics": 3.0,
        "alerts": 2.5,
        "topology": 0.0,
    }

    def choose(self, observation: dict, actions: list[ToolAction]) -> ToolAction:
        if not actions:
            raise ValueError("No actions are available")
        start_service = observation.get("start_service")
        remaining = int(observation.get("tool_calls_remaining", 0))

        if remaining >= 2:
            topology = next(
                (
                    action
                    for action in actions
                    if action.tool == "topology" and action.service == start_service
                ),
                None,
            )
            if topology is not None:
                return topology

        start_alerts = next(
            (
                action
                for action in actions
                if action.tool == "alerts" and action.service == start_service
            ),
            None,
        )
        if start_alerts is not None:
            return start_alerts

        mentions = self._cross_service_mentions(observation)
        start_has_untried = any(
            action.service == start_service and action.tool != "stop"
            for action in actions
        )
        if not start_has_untried and not mentions:
            stop = next((action for action in actions if action.tool == "stop"), None)
            if stop is not None:
                return stop

        evidence_actions = [
            action
            for action in actions
            if action.tool in ("alerts", "metrics", "logs", "changes")
        ]
        candidates = evidence_actions or [
            action for action in actions if action.tool == "topology"
        ]
        if not candidates:
            stop = next((action for action in actions if action.tool == "stop"), None)
            return stop if stop is not None else actions[0]

        signals = observation.get("signals", {})
        action_costs = observation.get("action_costs", {})
        best_action: ToolAction | None = None
        best_score = float("-inf")
        for action in candidates:
            service = action.service or ""
            signal = signals.get(service, {})
            score = float(mentions.get(service, 0)) * 10.0
            score += float(signal.get("alerts_critical", 0)) * 4.0
            score += float(signal.get("alerts_total", 0)) * 1.0
            if signal.get("logs_error_count", 0) > 0:
                score += 3.0
            if signal.get("changes_count", 0) > 0:
                score += 2.0
            if signal.get("metrics_count", 0) > 0:
                score += 1.0
            if service == start_service:
                score += 0.5
            score += self.category_priority.get(action.tool, 0.0)
            score -= 0.1 * float(action_costs.get(action.tool, 0.0))
            if best_action is None or score > best_score + 1e-9 or (
                abs(score - best_score) <= 1e-9 and action.key < best_action.key
            ):
                best_action = action
                best_score = score
        assert best_action is not None
        return best_action

    @staticmethod
    def _cross_service_mentions(observation: dict) -> dict[str, int]:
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
                if summary is None:
                    continue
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


class OraclePolicy:
    """Follows a precomputed optimal action sequence (planner output)."""

    name = "oracle"

    def __init__(self, plan: list[ToolAction]) -> None:
        self._plan = deque(plan)

    def choose(self, observation: dict, actions: list[ToolAction]) -> ToolAction:
        if not actions:
            raise ValueError("No actions are available")
        valid = {action.key: action for action in actions}
        while self._plan:
            action = self._plan.popleft()
            if action.key in valid:
                return valid[action.key]
        stop = next((action for action in actions if action.tool == "stop"), None)
        return stop if stop is not None else actions[0]


def optimal_plan(env: IncidentToolEnv, episode: IncidentEpisode) -> list[ToolAction]:
    """Exact planning on the deterministic MDP (returns an optimal action sequence)."""
    env.reset(episode)
    services = sorted(env.available_services)
    effects: dict[str, dict] = {}
    for service in services:
        for tool in CATEGORIES:
            action = ToolAction(tool=tool, service=service)  # type: ignore[arg-type]
            effects[action.key] = env.action_effect(action)

    coverage_cache: dict[frozenset[str], float] = {}

    def coverage_of(called: frozenset[str]) -> float:
        cached = coverage_cache.get(called)
        if cached is not None:
            return cached
        units: set[int] = set()
        for key in called:
            units.update(effects[key]["matched_units"])
        value = env.coverage_for_units(units)
        coverage_cache[called] = value
        return value

    memo: dict[tuple[frozenset[str], frozenset[str]], tuple[float, str | None]] = {}

    def solve(
        discovered: frozenset[str],
        called: frozenset[str],
    ) -> float:
        state = (discovered, called)
        cached = memo.get(state)
        if cached is not None:
            return cached[0]
        coverage = coverage_of(called)
        best_value = coverage  # stop now
        best_action: str | None = None
        if len(called) < env.max_tool_calls:
            for service in sorted(discovered):
                for tool in CATEGORIES:
                    key = f"{tool}:{service}"
                    if key in called:
                        continue
                    effect = effects.get(key)
                    if effect is None:
                        continue
                    new_units = effect["matched_units"] - {
                        unit
                        for called_key in called
                        for unit in effects[called_key]["matched_units"]
                    }
                    new_neighbors = effect["neighbors"] - discovered
                    if not new_units and not new_neighbors:
                        # No new evidence and no discovery: strictly dominated by stopping.
                        continue
                    next_discovered = discovered | effect["neighbors"]
                    next_called = called | frozenset({key})
                    value = (
                        solve(next_discovered, next_called)
                        - env.call_penalty
                        - env.cost_penalty * effect["cost"]
                    )
                    if value > best_value + 1e-9:
                        best_value = value
                        best_action = key
        memo[state] = (best_value, best_action)
        return best_value

    discovered = frozenset({env.start_service})
    called: frozenset[str] = frozenset()
    solve(discovered, called)
    plan: list[ToolAction] = []
    while True:
        _, best_action = memo[(discovered, called)]
        if best_action is None:
            break
        tool, service = best_action.split(":", 1)
        action = ToolAction(tool=tool, service=service)  # type: ignore[arg-type]
        plan.append(action)
        effect = effects[best_action]
        discovered = discovered | effect["neighbors"]
        called = called | frozenset({best_action})
    return plan


def run_episode(
    environment: IncidentToolEnv,
    policy: ToolPolicy,
    episode,
    *,
    max_steps: int | None = None,
) -> dict:
    """Run a policy on one replay case and return a serializable trajectory."""
    observation = environment.reset(episode)
    transitions = []
    limit = max_steps or environment.max_tool_calls + 1

    for _ in range(limit):
        actions = environment.valid_actions()
        if not actions:
            break
        action = policy.choose(observation, actions)
        next_observation, reward, done, info = environment.step(action)
        transitions.append(
            {
                "observation": observation,
                "action": action.key,
                "reward": round(reward, 6),
                "next_observation": next_observation,
                "done": done,
                "info": {
                    key: value
                    for key, value in info.items()
                    if key != "result"
                },
            }
        )
        observation = next_observation
        if done:
            break

    coverage = round(environment.grounded_evidence_coverage(), 4)
    return {
        "case_id": episode.case.id,
        "incident_id": episode.case.incident_id,
        "policy": policy.name,
        "tool_calls": environment.tool_calls,
        "cumulative_cost": round(environment.cumulative_cost, 4),
        "evidence_coverage": coverage,
        "grounded_evidence_coverage": coverage,
        "category_coverage": round(environment.category_coverage(), 4),
        "satisfied_evidence": environment.satisfied_evidence(),
        "evidence_units_total": environment.evidence_units_total,
        "total_reward": round(sum(item["reward"] for item in transitions), 4),
        "trajectory": transitions,
        "final_observation": observation,
    }
