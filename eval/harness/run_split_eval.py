"""Evaluate policies with incident-window grouped (leave-one-out) held-out folds.

Examples:
    python -m eval.harness.run_split_eval \
        --dataset eval/datasets/incidents.jsonl --data-dir data/incidents \
        --dataset eval/datasets/synthetic_incidents.jsonl --data-dir eval/harness/scenarios
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.harness.incident_env import (
    DEFAULT_CALL_PENALTY,
    DEFAULT_COST_PENALTY,
    IncidentToolEnv,
    IncidentEpisode,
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
from eval.harness.run_policy_eval import BASELINE_POLICIES, POLICIES
from eval.harness.splits import leave_one_incident_out

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "eval" / "datasets" / "incidents.jsonl"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "incidents"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leave-one-incident-out evaluation for Harness policies"
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Dataset JSONL path; repeat to combine sources (pair with --data-dir)",
    )
    parser.add_argument(
        "--data-dir",
        action="append",
        default=None,
        help="Replay root directory; repeat to match each --dataset",
    )
    parser.add_argument("--max-tool-calls", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--call-penalty", type=float, default=DEFAULT_CALL_PENALTY)
    parser.add_argument("--cost-penalty", type=float, default=DEFAULT_COST_PENALTY)
    parser.add_argument("--output", default=None)
    return parser


def load_episode_sources(
    dataset_paths: list[str],
    data_dirs: list[str],
) -> list[IncidentEpisode]:
    if len(dataset_paths) != len(data_dirs):
        raise ValueError("--dataset and --data-dir must be provided in matching pairs")
    episodes: list[IncidentEpisode] = []
    seen_incidents: dict[str, Path] = {}
    for dataset_path, data_dir in zip(dataset_paths, data_dirs):
        loaded = load_episodes(dataset_path, data_dir)
        if not loaded:
            raise ValueError(f"No incident cases found in {dataset_path}")
        for episode in loaded:
            incident_id = episode.case.incident_id
            previous_root = seen_incidents.get(incident_id)
            if previous_root is not None and previous_root != episode.replay_dir:
                raise ValueError(
                    f"Incident {incident_id} appears in multiple replay roots: "
                    f"{previous_root} and {episode.replay_dir}"
                )
            seen_incidents[incident_id] = episode.replay_dir
            episodes.append(episode)
    return episodes


def _policy_sequence(
    policy_name: str,
    args: argparse.Namespace,
    environment: IncidentToolEnv,
    episode: IncidentEpisode,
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
    episodes: list[IncidentEpisode],
    environment: IncidentToolEnv,
) -> list[dict]:
    results = []
    for episode in episodes:
        policy = _policy_sequence(policy_name, args, environment, episode)
        results.append(run_episode(environment, policy, episode))
    return results


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _summary(
    results: list[dict],
    oracle_rewards: dict[str, float],
) -> dict:
    return {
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
    }


def evaluate_splits(args: argparse.Namespace) -> dict:
    dataset_paths = args.dataset or [str(DEFAULT_DATASET)]
    data_dirs = args.data_dir or [str(DEFAULT_DATA_DIR)]
    episodes = load_episode_sources(dataset_paths, data_dirs)
    if args.max_tool_calls < 1:
        raise ValueError("--max-tool-calls must be at least 1")
    if args.call_penalty < 0 or args.cost_penalty < 0:
        raise ValueError("reward penalties cannot be negative")

    environment = IncidentToolEnv(
        data_dirs[0],
        max_tool_calls=args.max_tool_calls,
        call_penalty=args.call_penalty,
        cost_penalty=args.cost_penalty,
    )
    splits = leave_one_incident_out(episodes)
    all_results: dict[str, list[dict]] = {name: [] for name in POLICIES}
    fold_reports = []
    per_fold_metrics: dict[str, dict[str, list[float]]] = {
        name: {"mean_evidence_coverage": [], "mean_total_reward": [], "mean_oracle_gap": []}
        for name in POLICIES
    }

    for split in splits:
        oracle_results = _run_policy(args, "oracle", split.test, environment)
        oracle_rewards = {
            item["case_id"]: item["total_reward"] for item in oracle_results
        }
        fold_policies = {}
        for policy_name in POLICIES:
            results = (
                oracle_results
                if policy_name == "oracle"
                else _run_policy(args, policy_name, split.test, environment)
            )
            all_results[policy_name].extend(results)
            summary = _summary(results, oracle_rewards)
            fold_policies[policy_name] = summary
            for metric in ("mean_evidence_coverage", "mean_total_reward", "mean_oracle_gap"):
                per_fold_metrics[policy_name][metric].append(summary[metric])
        fold_reports.append(
            {
                "fold": split.name,
                "test_incidents": sorted(
                    {item.case.incident_id for item in split.test}
                ),
                "train_incidents": sorted(
                    {item.case.incident_id for item in split.train}
                ),
                "train_cases": len(split.train),
                "test_cases": len(split.test),
                "policies": fold_policies,
            }
        )

    oracle_rewards_all = {
        item["case_id"]: item["total_reward"] for item in all_results["oracle"]
    }
    policy_summaries = {}
    for policy_name in POLICIES:
        summary = _summary(all_results[policy_name], oracle_rewards_all)
        summary["macro_mean_evidence_coverage"] = _mean(
            per_fold_metrics[policy_name]["mean_evidence_coverage"]
        )
        summary["macro_mean_total_reward"] = _mean(
            per_fold_metrics[policy_name]["mean_total_reward"]
        )
        summary["macro_mean_oracle_gap"] = _mean(
            per_fold_metrics[policy_name]["mean_oracle_gap"]
        )
        policy_summaries[policy_name] = summary

    return {
        "dataset_sources": [
            {"dataset": str(dataset), "data_dir": str(data_dir)}
            for dataset, data_dir in zip(dataset_paths, data_dirs)
        ],
        "cases": len(episodes),
        "incidents": sorted({episode.case.incident_id for episode in episodes}),
        "max_tool_calls": args.max_tool_calls,
        "call_penalty": args.call_penalty,
        "cost_penalty": args.cost_penalty,
        "baseline_policies": list(BASELINE_POLICIES),
        "folds": fold_reports,
        "policies": policy_summaries,
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    report = evaluate_splits(args)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
