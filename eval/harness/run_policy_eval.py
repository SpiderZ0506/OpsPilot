"""Evaluate deterministic tool policies on replay-backed incident cases.

Examples:
    python -m eval.harness.run_policy_eval \
        --incident checkout-contract-regression-20261207

    python -m eval.harness.run_policy_eval \
        --incident checkout-contract-regression-20261207 --policy oracle

    python -m eval.harness.run_policy_eval --compare --incident checkout-contract-regression-20261207

    python -m eval.harness.run_policy_eval --compare
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.harness.incident_env import (
    DEFAULT_CALL_PENALTY,
    DEFAULT_COST_PENALTY,
    IncidentToolEnv,
    load_episodes,
)
from eval.harness.policies import (
    FixedOrderPolicy,
    OraclePolicy,
    RandomPolicy,
    StartServiceSweepPolicy,
    TopologyFirstPolicy,
    optimal_plan,
    run_episode,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_POLICIES = (
    "fixed_order",
    "start_service_sweep",
    "topology_first",
    "random",
)
POLICIES = (*BASELINE_POLICIES, "oracle")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate tool-selection baselines on incident replays"
    )
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "eval" / "datasets" / "incidents.jsonl"),
    )
    parser.add_argument(
        "--data-dir",
        default=str(PROJECT_ROOT / "data" / "incidents"),
    )
    parser.add_argument(
        "--incident",
        default=None,
        help="Replay incident window to evaluate; omit to use all dataset cases",
    )
    parser.add_argument("--max-tool-calls", type=int, default=6)
    parser.add_argument(
        "--policy",
        choices=POLICIES,
        default="fixed_order",
        help="Policy to evaluate (oracle is exact planning upper bound)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare all baselines and oracle on the same episodes/budget",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for random policy")
    parser.add_argument(
        "--call-penalty",
        type=float,
        default=DEFAULT_CALL_PENALTY,
        help="Per tool-call penalty in reward v2",
    )
    parser.add_argument(
        "--cost-penalty",
        type=float,
        default=DEFAULT_COST_PENALTY,
        help="Per unit tool-cost penalty in reward v2",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--include-trajectories",
        action="store_true",
        help="Include detailed observations and actions in the report",
    )
    return parser


def _make_environment(args: argparse.Namespace) -> IncidentToolEnv:
    if args.max_tool_calls < 1:
        raise ValueError("--max-tool-calls must be at least 1")
    if args.call_penalty < 0 or args.cost_penalty < 0:
        raise ValueError("reward penalties cannot be negative")
    return IncidentToolEnv(
        args.data_dir,
        max_tool_calls=args.max_tool_calls,
        call_penalty=args.call_penalty,
        cost_penalty=args.cost_penalty,
    )


def _load_episodes(args: argparse.Namespace):
    episodes = load_episodes(
        args.dataset,
        args.data_dir,
        incident_id=args.incident,
    )
    if not episodes:
        scope = args.incident or "dataset"
        raise ValueError(f"No incident cases found for {scope}")
    return episodes


def _policy_for(
    policy_name: str,
    args: argparse.Namespace,
    environment: IncidentToolEnv,
    episode,
):
    if policy_name == "oracle":
        return OraclePolicy(optimal_plan(environment, episode))
    if policy_name == "random":
        return RandomPolicy(seed=args.seed)
    if policy_name == "start_service_sweep":
        return StartServiceSweepPolicy()
    if policy_name == "topology_first":
        return TopologyFirstPolicy()
    return FixedOrderPolicy()


def _run_policy(
    args: argparse.Namespace,
    policy_name: str,
    episodes,
    environment: IncidentToolEnv,
) -> list[dict]:
    results = []
    for episode in episodes:
        policy = _policy_for(policy_name, args, environment, episode)
        results.append(run_episode(environment, policy, episode))
    return results


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _summarize_results(
    policy_name: str,
    results: list[dict],
    oracle_rewards: dict[str, float],
    *,
    include_results: bool = False,
    include_trajectories: bool = False,
) -> dict:
    incidents = sorted({item["incident_id"] for item in results})
    by_incident = {}
    for incident in incidents:
        subset = [item for item in results if item["incident_id"] == incident]
        by_incident[incident] = {
            "cases": len(subset),
            "mean_evidence_coverage": _mean(
                [item["grounded_evidence_coverage"] for item in subset]
            ),
            "mean_category_coverage": _mean(
                [item["category_coverage"] for item in subset]
            ),
            "mean_tool_calls": _mean([item["tool_calls"] for item in subset]),
            "mean_cost": _mean([item["cumulative_cost"] for item in subset]),
            "mean_total_reward": _mean([item["total_reward"] for item in subset]),
            "mean_oracle_gap": _mean(
                [
                    oracle_rewards.get(item["case_id"], item["total_reward"])
                    - item["total_reward"]
                    for item in subset
                ]
            ),
        }
    summary = {
        "policy": policy_name,
        "cases": len(results),
        "mean_tool_calls": _mean([item["tool_calls"] for item in results]),
        "mean_cost": _mean([item["cumulative_cost"] for item in results]),
        "mean_evidence_coverage": _mean(
            [item["grounded_evidence_coverage"] for item in results]
        ),
        "mean_category_coverage": _mean(
            [item["category_coverage"] for item in results]
        ),
        "mean_total_reward": _mean([item["total_reward"] for item in results]),
        "mean_oracle_gap": _mean(
            [
                oracle_rewards.get(item["case_id"], item["total_reward"])
                - item["total_reward"]
                for item in results
            ]
        ),
        "by_incident": by_incident,
    }
    if include_results:
        summary["results"] = [
            {
                key: value
                for key, value in item.items()
                if include_trajectories
                or key not in {"trajectory", "final_observation"}
            }
            for item in results
        ]
    return summary


def evaluate(args: argparse.Namespace) -> dict:
    episodes = _load_episodes(args)
    environment = _make_environment(args)
    results = _run_policy(args, args.policy, episodes, environment)

    report = {
        "incident_id": args.incident or "all",
        "policy": args.policy,
        "environment": "replay",
        "cases": len(results),
        "max_tool_calls": args.max_tool_calls,
        "call_penalty": args.call_penalty,
        "cost_penalty": args.cost_penalty,
        "mean_tool_calls": _mean([item["tool_calls"] for item in results]),
        "mean_cost": _mean([item["cumulative_cost"] for item in results]),
        # Reward v2 coverage is grounded (service + fact keywords), not non-empty categories.
        "mean_evidence_coverage": _mean(
            [item["grounded_evidence_coverage"] for item in results]
        ),
        "mean_category_coverage": _mean(
            [item["category_coverage"] for item in results]
        ),
        "mean_total_reward": _mean([item["total_reward"] for item in results]),
        "results": [
            {
                key: value
                for key, value in item.items()
                if args.include_trajectories
                or key not in {"trajectory", "final_observation"}
            }
            for item in results
        ],
    }
    return report


def compare_policies(args: argparse.Namespace) -> dict:
    """Run all baselines and oracle on the same episodes, budget, and penalties."""
    episodes = _load_episodes(args)
    environment = _make_environment(args)
    results_by_policy: dict[str, list[dict]] = {}
    for policy_name in POLICIES:
        results_by_policy[policy_name] = _run_policy(
            args,
            policy_name,
            episodes,
            environment,
        )
    oracle_rewards = {
        item["case_id"]: item["total_reward"]
        for item in results_by_policy["oracle"]
    }
    summaries = [
        _summarize_results(
            policy_name,
            results_by_policy[policy_name],
            oracle_rewards,
            include_results=policy_name == args.policy,
            include_trajectories=args.include_trajectories,
        )
        for policy_name in POLICIES
    ]
    return {
        "dataset": str(args.dataset),
        "incident_id": args.incident or "all",
        "environment": "replay",
        "cases": len(episodes),
        "incidents": sorted({episode.case.incident_id for episode in episodes}),
        "max_tool_calls": args.max_tool_calls,
        "call_penalty": args.call_penalty,
        "cost_penalty": args.cost_penalty,
        "policies": summaries,
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    report = compare_policies(args) if args.compare else evaluate(args)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
