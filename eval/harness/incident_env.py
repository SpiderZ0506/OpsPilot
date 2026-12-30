"""A deterministic tool-selection environment for incident replay experiments.

The environment exposes only query-visible context and tool observations. Gold
labels stay on the episode object and are not included in policy observations.
It intentionally does not call an LLM, so policy experiments are reproducible
and can isolate evidence-acquisition behavior from answer-generation quality.

Reward v2 objective (per episode)::

    grounded_evidence_coverage - call_penalty * tool_calls - cost_penalty * cost

Each tool step returns the incremental change in grounded evidence coverage
minus the call/tool cost penalties; ``stop`` returns 0. Summing step rewards
therefore telescopes exactly to the objective above, without a duplicated
terminal bonus.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from eval.schemas import EvidenceRequirement, IncidentCase
from agent.tools.sources.replay import ReplayProvider


ToolName = Literal["alerts", "metrics", "logs", "changes", "topology", "stop"]
CATEGORIES: tuple[str, ...] = ("alerts", "metrics", "logs", "changes", "topology")
TOOL_COSTS = {
    "alerts": 1.0,
    "metrics": 1.0,
    "logs": 1.2,
    "changes": 1.0,
    "topology": 0.6,
    "stop": 0.0,
}
TOOL_TO_EVIDENCE = {category: category for category in CATEGORIES}
DEFAULT_CALL_PENALTY = 0.05
DEFAULT_COST_PENALTY = 0.02
TIME_RANGES = (
    "最近1小时",
    "最近24小时",
    "最近7天",
    "今天",
    "本周",
    "本月",
)
_PROVIDER_CACHE: dict[tuple[str, str], ReplayProvider] = {}


def clear_provider_cache() -> None:
    """Drop cached replay providers (useful after regenerating fixture files)."""
    _PROVIDER_CACHE.clear()


@dataclass(frozen=True)
class ToolAction:
    tool: ToolName
    service: str | None = None

    @property
    def key(self) -> str:
        return f"{self.tool}:{self.service or '-'}"


@dataclass(frozen=True)
class IncidentEpisode:
    case: IncidentCase
    replay_dir: Path


def load_episodes(
    dataset_path: str | Path,
    data_dir: str | Path = "data/incidents",
    *,
    incident_id: str | None = None,
) -> list[IncidentEpisode]:
    """Load validated incident cases and bind each to its replay root."""
    episodes: list[IncidentEpisode] = []
    dataset = Path(dataset_path)
    with dataset.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            content = line.strip()
            if not content or content.startswith("#"):
                continue
            try:
                case = IncidentCase.model_validate_json(content)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(
                    f"{dataset}:{line_number} invalid incident case: {exc}"
                ) from exc
            if incident_id is None or case.incident_id == incident_id:
                episodes.append(IncidentEpisode(case, Path(data_dir)))
    return episodes


def _result_text(result: Any) -> str:
    """Searchable text from raw tool results, including non-empty dict keys."""
    values: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                if nested not in (None, "", [], {}):
                    values.append(str(key))
                collect(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                collect(nested)
        elif value is not None:
            values.append(str(value))

    collect(result)
    return " ".join(values).lower()


def _find_start_service(query: str, services: list[str]) -> str:
    """Pick the first replay service mentioned in the query, without hardcoding names."""
    lowered = (query or "").lower()
    matches: list[tuple[int, str]] = []
    for service in services:
        pattern = re.compile(
            rf"(?<![a-z0-9_-]){re.escape(service.lower())}(?![a-z0-9_-])"
        )
        match = pattern.search(lowered)
        if match is not None:
            matches.append((match.start(), service))
    if not matches:
        supported = ", ".join(sorted(services)) or "(none)"
        raise ValueError(
            "Incident query must mention a service present in replay topology; "
            f"supported: {supported}"
        )
    matches.sort(key=lambda item: (item[0], item[1]))
    return matches[0][1]


class IncidentToolEnv:
    """Replay-backed environment with deterministic, masked tool actions."""

    def __init__(
        self,
        data_dir: str | Path = "data/incidents",
        *,
        max_tool_calls: int = 6,
        tool_costs: dict[str, float] | None = None,
        call_penalty: float = DEFAULT_CALL_PENALTY,
        cost_penalty: float = DEFAULT_COST_PENALTY,
        include_query: bool = False,
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least 1")
        if call_penalty < 0 or cost_penalty < 0:
            raise ValueError("reward penalties cannot be negative")
        costs = dict(TOOL_COSTS)
        if tool_costs:
            costs.update(tool_costs)
        if any(cost < 0 for cost in costs.values()):
            raise ValueError("tool costs cannot be negative")

        self.data_dir = Path(data_dir)
        self.max_tool_calls = max_tool_calls
        self.tool_costs = costs
        self.call_penalty = float(call_penalty)
        self.cost_penalty = float(cost_penalty)
        self.include_query = bool(include_query)

        self.episode: IncidentEpisode | None = None
        self.provider: ReplayProvider | None = None
        self.start_service = ""
        self.time_range = "最近1小时"
        self.available_services: list[str] = []
        self.discovered_services: set[str] = set()
        self.observations: dict[str, dict[str, Any]] = {}
        self.service_signals: dict[str, dict[str, int]] = {}
        self.called_actions: set[str] = set()
        self.tool_calls = 0
        self.cumulative_cost = 0.0
        self._requirements: list[EvidenceRequirement] = []
        self._unit_weights: list[float] = []
        self._total_weight = 0.0
        self._category_required: set[str] = set()
        self.satisfied_units: set[int] = set()
        self.terminated = True

    def reset(self, episode: IncidentEpisode) -> dict[str, Any]:
        self.episode = episode
        cache_key = (str(episode.replay_dir), episode.case.incident_id)
        provider = _PROVIDER_CACHE.get(cache_key)
        if provider is None or not provider.available:
            provider = ReplayProvider(
                episode.replay_dir,
                incident_id=episode.case.incident_id,
            )
            _PROVIDER_CACHE[cache_key] = provider
        self.provider = provider
        if not self.provider.available:
            raise ValueError(
                f"Replay data unavailable for incident {episode.case.incident_id}"
            )

        self.available_services = list(self.provider.services)
        if not self.available_services:
            raise ValueError(
                f"Replay topology has no services for incident {episode.case.incident_id}"
            )
        self.start_service = _find_start_service(
            episode.case.query,
            self.available_services,
        )
        self.time_range = next(
            (value for value in TIME_RANGES if value in episode.case.query),
            "最近1小时",
        )
        self.discovered_services = {self.start_service}
        self.observations = {}
        self.service_signals = {}
        self._ensure_signal(self.start_service)
        self.called_actions = set()
        self.tool_calls = 0
        self.cumulative_cost = 0.0
        self._compile_requirements(episode.case)
        self.satisfied_units = set()
        self.terminated = False
        return self.observation()

    def _compile_requirements(self, case: IncidentCase) -> None:
        if case.evidence_spec:
            requirements = list(case.evidence_spec)
        else:
            requirements = [
                EvidenceRequirement(
                    id=f"legacy-{category}",
                    category=category,  # type: ignore[arg-type]
                    keywords=list(keywords),
                )
                for category, keywords in case.evidence_required.items()
            ]
        valid_units: list[EvidenceRequirement] = []
        for index, unit in enumerate(requirements):
            if unit.category not in CATEGORIES:
                raise ValueError(
                    f"Unsupported evidence category at index {index}: {unit.category}"
                )
            if unit.weight <= 0:
                raise ValueError("evidence unit weight must be positive")
            valid_units.append(unit)
        self._requirements = valid_units
        self._unit_weights = [float(unit.weight) for unit in valid_units]
        self._total_weight = sum(self._unit_weights)
        self._category_required = set(case.evidence_required)

    def _ensure_signal(self, service: str) -> dict[str, int]:
        return self.service_signals.setdefault(
            service,
            {
                "alerts_total": 0,
                "alerts_critical": 0,
                "logs_error_count": 0,
                "changes_count": 0,
                "metrics_count": 0,
                "topology_neighbors": 0,
            },
        )

    def valid_actions(self) -> list[ToolAction]:
        self._require_episode()
        if self.terminated:
            return []
        actions: list[ToolAction] = []
        for service in sorted(self.discovered_services):
            for tool in CATEGORIES:
                action = ToolAction(tool=tool, service=service)  # type: ignore[arg-type]
                if action.key not in self.called_actions:
                    actions.append(action)
        actions.append(ToolAction(tool="stop"))
        return actions

    def query_status(self) -> dict[str, dict[str, str]]:
        """Per discovered service/category query status: unqueried/available/empty."""
        self._require_episode()
        status: dict[str, dict[str, str]] = {}
        for service in sorted(self.discovered_services):
            row: dict[str, str] = {}
            for category in CATEGORIES:
                key = f"{category}:{service}"
                if key not in self.called_actions:
                    row[category] = "unqueried"
                else:
                    record = self.observations.get(service, {}).get(category)
                    row[category] = (
                        "available" if record and record.get("available") else "empty"
                    )
            status[service] = row
        return status

    def observation(self) -> dict[str, Any]:
        self._require_episode()
        observation: dict[str, Any] = {
            "start_service": self.start_service,
            "time_range": self.time_range,
            "discovered_services": sorted(self.discovered_services),
            "evidence": {
                service: categories
                for service, categories in sorted(self.observations.items())
            },
            "query_status": self.query_status(),
            "signals": {
                service: dict(self.service_signals.get(service) or self._ensure_signal(service))
                for service in sorted(self.discovered_services)
            },
            "tool_calls_used": self.tool_calls,
            "tool_calls_remaining": max(0, self.max_tool_calls - self.tool_calls),
            "cumulative_cost": round(self.cumulative_cost, 4),
            "action_costs": dict(self.tool_costs),
            "valid_actions": [action.key for action in self.valid_actions()],
        }
        if self.include_query and self.episode is not None:
            observation["query"] = self.episode.case.query
        return observation

    def action_effect(self, action: ToolAction) -> dict[str, Any]:
        """Pure action effect used by planning/search code; does not mutate state."""
        self._require_episode()
        if action.tool == "stop":
            return {"matched_units": frozenset(), "cost": 0.0, "neighbors": frozenset()}
        if action.service is None:
            raise ValueError("Tool actions require a service")
        result = self._query(action)
        matched = frozenset(self._matched_units(action, result))
        neighbors: frozenset[str] = frozenset()
        if action.tool == "topology" and isinstance(result, dict):
            neighbors = frozenset(
                service
                for service in list(result.get("upstream") or [])
                + list(result.get("downstream") or [])
                if service in self.available_services
            )
        return {
            "matched_units": matched,
            "cost": self.tool_costs[action.tool],
            "neighbors": neighbors,
        }

    def step(self, action: ToolAction) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self._require_episode()
        if self.terminated:
            raise RuntimeError("Episode is terminated; call reset() before step()")
        valid = {candidate.key: candidate for candidate in self.valid_actions()}
        if action.key not in valid:
            raise ValueError(f"Invalid or masked action: {action.key}")

        if action.tool == "stop":
            self.terminated = True
            coverage = self.grounded_evidence_coverage()
            info = self._info(action, None)
            info.update(
                {
                    "evidence_coverage": coverage,
                    "grounded_evidence_coverage": coverage,
                    "category_coverage": self.category_coverage(),
                    "new_evidence": False,
                    "useful": False,
                    "new_evidence_units": [],
                    "step_cost": 0.0,
                    "termination_reason": "policy_stop",
                }
            )
            return self.observation(), 0.0, True, info

        if self.tool_calls >= self.max_tool_calls:
            self.terminated = True
            coverage = self.grounded_evidence_coverage()
            info = self._info(action, None)
            info.update(
                {
                    "evidence_coverage": coverage,
                    "grounded_evidence_coverage": coverage,
                    "category_coverage": self.category_coverage(),
                    "new_evidence": False,
                    "useful": False,
                    "new_evidence_units": [],
                    "step_cost": 0.0,
                    "termination_reason": "tool_budget_exhausted",
                }
            )
            return self.observation(), 0.0, True, info

        assert self.provider is not None
        assert action.service is not None
        previous_coverage = self.grounded_evidence_coverage()
        result = self._query(action)
        self.called_actions.add(action.key)
        self.tool_calls += 1
        step_cost = self.tool_costs[action.tool]
        self.cumulative_cost += step_cost

        service_observations = self.observations.setdefault(action.service, {})
        previous_record = service_observations.get(action.tool)
        service_observations[action.tool] = {
            "available": bool(result)
            or bool(previous_record and previous_record.get("available")),
            "summary": self._evidence_summary(action.tool, result),
        }

        self._update_signals(action, result)
        if action.tool == "topology" and isinstance(result, dict):
            neighbors = list(result.get("upstream") or []) + list(
                result.get("downstream") or []
            )
            self.discovered_services.update(
                service for service in neighbors if service in self.available_services
            )
            for service in self.discovered_services:
                self._ensure_signal(service)

        matched = self._matched_units(action, result)
        new_units = [index for index in matched if index not in self.satisfied_units]
        self.satisfied_units.update(new_units)
        coverage = self.grounded_evidence_coverage()
        reward = (
            coverage
            - previous_coverage
            - self.call_penalty
            - self.cost_penalty * step_cost
        )
        if self.tool_calls >= self.max_tool_calls:
            self.terminated = True

        info = self._info(action, result)
        info.update(
            {
                "new_evidence": bool(new_units),
                "useful": bool(new_units),
                "new_evidence_units": [
                    self._unit_label(index) for index in new_units
                ],
                "step_cost": step_cost,
                "evidence_coverage": coverage,
                "grounded_evidence_coverage": coverage,
                "category_coverage": self.category_coverage(),
                "termination_reason": (
                    "tool_budget_exhausted" if self.terminated else None
                ),
            }
        )
        return self.observation(), reward, self.terminated, info

    def _update_signals(self, action: ToolAction, result: Any) -> None:
        assert action.service is not None
        if not result:
            return
        signals = self._ensure_signal(action.service)
        if action.tool == "alerts" and isinstance(result, dict):
            signals["alerts_total"] = int(result.get("total") or 0)
            signals["alerts_critical"] = int(result.get("critical") or 0)
        elif action.tool == "metrics" and isinstance(result, dict):
            signals["metrics_count"] = len(result.get("metrics") or {})
        elif action.tool == "logs" and isinstance(result, dict):
            signals["logs_error_count"] = int(result.get("error_count") or 0)
        elif action.tool == "changes" and isinstance(result, list):
            signals["changes_count"] = len(result)
        elif action.tool == "topology" and isinstance(result, dict):
            signals["topology_neighbors"] = len(
                result.get("upstream") or []
            ) + len(result.get("downstream") or [])

    def _matched_units(self, action: ToolAction, result: Any) -> list[int]:
        if not result:
            return []
        text = _result_text(result)
        matched: list[int] = []
        for index, unit in enumerate(self._requirements):
            if unit.category != action.tool:
                continue
            if unit.services and action.service not in unit.services:
                continue
            if unit.keywords:
                terms = [keyword.lower() for keyword in unit.keywords if keyword]
                if terms and not any(term in text for term in terms):
                    continue
            if unit.keywords_all:
                terms_all = [
                    keyword.lower() for keyword in unit.keywords_all if keyword
                ]
                if terms_all and not all(term in text for term in terms_all):
                    continue
            matched.append(index)
        return matched

    def _unit_label(self, index: int) -> str:
        unit = self._requirements[index]
        return unit.id or f"unit-{index}"

    def grounded_evidence_coverage(self) -> float:
        """Weighted fraction of grounded evidence units satisfied so far."""
        self._require_episode()
        return self.coverage_for_units(self.satisfied_units)

    def coverage_for_units(self, unit_indices: set[int] | frozenset[int]) -> float:
        """Weighted coverage for an arbitrary set of unit indices (used by planning)."""
        if self.episode is None:
            raise RuntimeError("Call reset() with an IncidentEpisode first")
        if self._total_weight <= 0:
            return 1.0
        found_weight = sum(
            weight
            for index, weight in enumerate(self._unit_weights)
            if index in unit_indices
        )
        return found_weight / self._total_weight

    def evidence_coverage(self) -> float:
        """Alias for grounded evidence coverage (reward v2 semantics)."""
        return self.grounded_evidence_coverage()

    def category_coverage(self) -> float:
        """Legacy diagnostic: required categories with any non-empty result."""
        self._require_episode()
        required = self._category_required
        if not required:
            return 1.0
        found = {
            category
            for categories in self.observations.values()
            for category, record in categories.items()
            if (
                isinstance(record, dict)
                and record.get("available")
                and category in required
            )
        }
        return len(found) / len(required)

    def satisfied_evidence(self) -> list[str]:
        self._require_episode()
        return [self._unit_label(index) for index in sorted(self.satisfied_units)]

    @property
    def evidence_units_total(self) -> int:
        return len(self._requirements)

    def _query(self, action: ToolAction) -> Any:
        assert self.provider is not None
        assert action.service is not None
        if action.tool == "alerts":
            return self.provider.get_alerts(action.service, self.time_range)
        if action.tool == "metrics":
            return self.provider.get_metrics(action.service, self.time_range)
        if action.tool == "logs":
            return self.provider.get_logs(action.service, self.time_range)
        if action.tool == "changes":
            return self.provider.get_changes(action.service, self.time_range)
        if action.tool == "topology":
            return self.provider.get_topology(action.service)
        raise ValueError(f"Unsupported tool: {action.tool}")

    @staticmethod
    def _result_summary(result: Any) -> dict[str, Any] | None:
        if result is None or result == [] or result == {}:
            return None
        if isinstance(result, dict):
            return {
                "keys": sorted(str(key) for key in result),
                "items": len(result),
            }
        if isinstance(result, list):
            return {"items": len(result)}
        return {"type": type(result).__name__}

    @staticmethod
    def _evidence_summary(tool: str, result: Any) -> dict[str, Any] | None:
        """Keep decision-relevant returned facts while bounding observation size."""
        if not result:
            return None
        if tool == "alerts" and isinstance(result, dict):
            return {
                "total": result.get("total"),
                "alerts": [
                    {
                        "name": item.get("name"),
                        "severity": item.get("severity"),
                        "description": item.get("description"),
                    }
                    for item in result.get("alerts", [])[:5]
                ],
            }
        if tool == "metrics" and isinstance(result, dict):
            metrics = result.get("metrics", {})
            return {
                name: {
                    key: metric.get(key)
                    for key in ("current", "avg", "p95", "trend_percent", "unit")
                    if key in metric
                }
                for name, metric in list(metrics.items())[:12]
                if isinstance(metric, dict)
            }
        if tool == "logs" and isinstance(result, dict):
            return {
                "error_count": result.get("error_count"),
                "top_errors": [
                    {
                        "template": item.get("template"),
                        "count": item.get("count"),
                    }
                    for item in result.get("top_errors", [])[:5]
                ],
            }
        if tool == "changes" and isinstance(result, list):
            return [
                {
                    key: item.get(key)
                    for key in (
                        "change_id", "id", "service", "type", "kind",
                        "description", "summary", "started_at", "status",
                    )
                    if key in item
                }
                for item in result[:5]
            ]
        if tool == "topology" and isinstance(result, dict):
            return {
                key: result.get(key)
                for key in ("role", "upstream", "downstream", "middleware")
                if key in result
            }
        return self._result_summary(result)

    def _info(self, action: ToolAction, result: Any) -> dict[str, Any]:
        return {
            "action": action.key,
            "result": result,
            "result_summary": self._result_summary(result),
            "source": "replay",
        }

    def _require_episode(self) -> None:
        if self.episode is None:
            raise RuntimeError("Call reset() with an IncidentEpisode first")
