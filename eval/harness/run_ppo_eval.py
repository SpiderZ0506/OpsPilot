"""Train a small PPO policy per leave-one-incident-out fold and compare it.

Example:
    python -m eval.harness.run_ppo_eval \
        --dataset eval/datasets/synthetic_incidents.jsonl --data-dir eval/harness/scenarios
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch

from eval.harness.incident_env import (
    DEFAULT_CALL_PENALTY,
    DEFAULT_COST_PENALTY,
    IncidentEpisode,
    IncidentToolEnv,
)
from eval.harness.policies import run_episode
from eval.harness.ppo import EnsemblePPOPolicy, PPOConfig, PPOPolicy, train_ppo
from eval.harness.run_policy_eval import POLICIES, _summarize_results
from eval.harness.run_split_eval import (
    DEFAULT_DATA_DIR,
    DEFAULT_DATASET,
    _mean,
    _run_policy,
    _summary,
    load_episode_sources,
)
from eval.harness.splits import leave_one_incident_out

EVAL_POLICIES = ("fixed_order", "start_service_sweep", "topology_first", "random", "ppo", "oracle")


def _policies_for(args: argparse.Namespace) -> list[str]:
    policies = list(EVAL_POLICIES)
    if getattr(args, "compare_scratch", False) and args.bc_epochs > 0:
        policies.insert(policies.index("oracle"), "ppo_scratch")
    return policies


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/evaluate a small PPO tool policy on grouped folds"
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
    parser.add_argument(
        "--train-dataset",
        action="append",
        default=None,
        help="Fixed-split mode: training dataset JSONL (repeatable)",
    )
    parser.add_argument(
        "--train-data-dir",
        action="append",
        default=None,
        help="Fixed-split mode: training replay root (pair with --train-dataset)",
    )
    parser.add_argument(
        "--test-dataset",
        action="append",
        default=None,
        help="Fixed-split mode: held-out test dataset JSONL (repeatable)",
    )
    parser.add_argument(
        "--test-data-dir",
        action="append",
        default=None,
        help="Fixed-split mode: held-out replay root (pair with --test-dataset)",
    )
    parser.add_argument("--max-tool-calls", type=int, default=6)
    parser.add_argument("--call-penalty", type=float, default=DEFAULT_CALL_PENALTY)
    parser.add_argument("--cost-penalty", type=float, default=DEFAULT_COST_PENALTY)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--rollout-episodes", type=int, default=48)
    parser.add_argument("--update-epochs", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument(
        "--bc-epochs",
        type=int,
        default=0,
        help="Behavior-cloning epochs from oracle trajectories before PPO (0=off)",
    )
    parser.add_argument("--bc-lr", type=float, default=1e-2)
    parser.add_argument(
        "--compare-scratch",
        action="store_true",
        help="Also train/evaluate PPO without BC warm start as ppo_scratch",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seeds",
        default=None,
        help=(
            "Comma-separated seeds for multi-seed fixed-split evaluation + "
            "mean-logits ensemble (overrides --seed)"
        ),
    )
    parser.add_argument("--save-model", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--include-history",
        action="store_true",
        help="Include per-fold PPO training history in the report",
    )
    return parser


def _run_ppo_for_episodes(
    args: argparse.Namespace,
    model,
    episodes: list[IncidentEpisode],
    environment: IncidentToolEnv,
) -> list[dict]:
    policy = PPOPolicy(model, deterministic=True, seed=args.seed)
    return [run_episode(environment, policy, episode) for episode in episodes]


def _base_config(args: argparse.Namespace, *, seed: int) -> PPOConfig:
    return PPOConfig(
        hidden_size=args.hidden_size,
        lr=args.lr,
        gamma=args.gamma,
        entropy_coef=args.entropy_coef,
        rollout_episodes=args.rollout_episodes,
        update_epochs=args.update_epochs,
        iterations=args.iterations,
        bc_epochs=args.bc_epochs,
        bc_lr=args.bc_lr,
        seed=seed,
    )


def _parse_seeds(args: argparse.Namespace) -> list[int]:
    raw = getattr(args, "seeds", None)
    if raw is None:
        return [int(args.seed)]
    if isinstance(raw, (list, tuple)):
        parts = [str(item).strip() for item in raw if str(item).strip()]
    else:
        parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    seeds = [int(part) for part in parts]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    return seeds


def _run_ensemble_for_episodes(
    args: argparse.Namespace,
    models: list,
    episodes: list[IncidentEpisode],
    environment: IncidentToolEnv,
    *,
    name: str,
) -> list[dict]:
    policy = EnsemblePPOPolicy(
        models,
        name=name,
        deterministic=True,
        seed=args.seed,
    )
    return [run_episode(environment, policy, episode) for episode in episodes]


def _aggregate_seed_summaries(
    policy_name: str,
    per_seed: dict[int, dict],
) -> dict:
    seeds = sorted(per_seed)
    first = per_seed[seeds[0]]
    aggregated: dict[str, object] = {
        "policy": policy_name,
        "cases": first["cases"],
        "runs": len(seeds),
        "seeds": seeds,
    }
    metric_keys = (
        "mean_tool_calls",
        "mean_cost",
        "mean_evidence_coverage",
        "mean_category_coverage",
        "mean_total_reward",
        "mean_oracle_gap",
    )
    for metric in metric_keys:
        values = [float(per_seed[seed][metric]) for seed in seeds]
        std_key = "std_" + metric[len("mean_"):]
        aggregated[metric] = round(statistics.mean(values), 4)
        aggregated[std_key] = round(statistics.pstdev(values), 4)
    incidents = sorted(first.get("by_incident", {}))
    by_incident = {}
    for incident in incidents:
        cov_values = [
            float(per_seed[seed]["by_incident"][incident]["mean_evidence_coverage"])
            for seed in seeds
            if incident in per_seed[seed].get("by_incident", {})
        ]
        reward_values = [
            float(per_seed[seed]["by_incident"][incident]["mean_total_reward"])
            for seed in seeds
            if incident in per_seed[seed].get("by_incident", {})
        ]
        gap_values = [
            float(per_seed[seed]["by_incident"][incident]["mean_oracle_gap"])
            for seed in seeds
            if incident in per_seed[seed].get("by_incident", {})
        ]
        by_incident[incident] = {
            "cases": first["by_incident"][incident]["cases"],
            "mean_evidence_coverage": round(statistics.mean(cov_values), 4)
            if cov_values
            else 0.0,
            "std_evidence_coverage": round(statistics.pstdev(cov_values), 4)
            if cov_values
            else 0.0,
            "mean_total_reward": round(statistics.mean(reward_values), 4)
            if reward_values
            else 0.0,
            "std_total_reward": round(statistics.pstdev(reward_values), 4)
            if reward_values
            else 0.0,
            "mean_oracle_gap": round(statistics.mean(gap_values), 4)
            if gap_values
            else 0.0,
            "std_oracle_gap": round(statistics.pstdev(gap_values), 4)
            if gap_values
            else 0.0,
        }
    aggregated["by_incident"] = by_incident
    aggregated["per_seed"] = {str(seed): per_seed[seed] for seed in seeds}
    return aggregated


def _evaluate_fixed_split(args: argparse.Namespace) -> dict:
    train_datasets = args.train_dataset or []
    train_data_dirs = args.train_data_dir or []
    test_datasets = args.test_dataset or []
    test_data_dirs = args.test_data_dir or []
    if not train_datasets or not train_data_dirs:
        raise ValueError(
            "Fixed-split mode requires --train-dataset and --train-data-dir"
        )
    if not test_datasets or not test_data_dirs:
        raise ValueError(
            "Fixed-split mode requires --test-dataset and --test-data-dir"
        )
    train_episodes = load_episode_sources(train_datasets, train_data_dirs)
    test_episodes = load_episode_sources(test_datasets, test_data_dirs)
    train_incidents = {episode.case.incident_id for episode in train_episodes}
    test_incidents = {episode.case.incident_id for episode in test_episodes}
    overlap = train_incidents & test_incidents
    if overlap:
        raise ValueError(
            f"Train/test incident leakage: {sorted(overlap)[:5]}"
        )
    train_case_ids = {episode.case.id for episode in train_episodes}
    test_case_ids = {episode.case.id for episode in test_episodes}
    if train_case_ids & test_case_ids:
        raise ValueError("Train/test case leakage detected")
    if args.max_tool_calls < 1:
        raise ValueError("--max-tool-calls must be at least 1")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")

    seeds = _parse_seeds(args)
    environment = IncidentToolEnv(
        train_data_dirs[0],
        max_tool_calls=args.max_tool_calls,
        call_penalty=args.call_penalty,
        cost_penalty=args.cost_penalty,
    )
    policies = _policies_for(args)
    base_config = _base_config(args, seed=seeds[0])
    models = []
    scratch_models = []
    train_ppo_runs: dict[str, dict] = {}
    train_scratch_runs: dict[str, dict] = {}
    for seed in seeds:
        config = _base_config(args, seed=seed)
        model, training = train_ppo(train_episodes, environment, config)
        models.append(model)
        train_ppo_runs[str(seed)] = {
            "bc": training["bc"],
            "final_rollout": training["final_rollout"],
        }
        if args.include_history:
            train_ppo_runs[str(seed)]["history"] = training["history"]
        if "ppo_scratch" in policies:
            scratch_config = _base_config(args, seed=seed)
            scratch_config.bc_epochs = 0
            scratch_model, scratch_training = train_ppo(
                train_episodes, environment, scratch_config
            )
            scratch_models.append(scratch_model)
            train_scratch_runs[str(seed)] = {
                "bc": scratch_training["bc"],
                "final_rollout": scratch_training["final_rollout"],
            }
            if args.include_history:
                train_scratch_runs[str(seed)]["history"] = scratch_training[
                    "history"
                ]

    oracle_results = _run_policy(args, "oracle", test_episodes, environment)
    oracle_rewards = {
        item["case_id"]: item["total_reward"] for item in oracle_results
    }
    policy_summaries = {}
    for policy_name in policies:
        if policy_name in ("ppo", "ppo_scratch"):
            continue
        if policy_name == "oracle":
            results = oracle_results
        else:
            results = _run_policy(args, policy_name, test_episodes, environment)
        policy_summaries[policy_name] = _summarize_results(
            policy_name,
            results,
            oracle_rewards,
        )

    def collect_seed_policy(policy_name: str, trained_models: list) -> None:
        per_seed = {}
        for seed, model in zip(seeds, trained_models):
            results = _run_ppo_for_episodes(
                args, model, test_episodes, environment
            )
            per_seed[seed] = _summarize_results(
                policy_name,
                results,
                oracle_rewards,
            )
        policy_summaries[policy_name] = _aggregate_seed_summaries(
            policy_name,
            per_seed,
        )

    if "ppo" in policies:
        collect_seed_policy("ppo", models)
    if "ppo_scratch" in policies:
        collect_seed_policy("ppo_scratch", scratch_models)

    if len(seeds) > 1:
        ensemble_results = _run_ensemble_for_episodes(
            args,
            models,
            test_episodes,
            environment,
            name="ppo_ensemble",
        )
        policy_summaries["ppo_ensemble"] = _summarize_results(
            "ppo_ensemble",
            ensemble_results,
            oracle_rewards,
        )
        policy_summaries["ppo_ensemble"]["ensemble_size"] = len(models)
        if "ppo_scratch" in policies:
            scratch_ensemble_results = _run_ensemble_for_episodes(
                args,
                scratch_models,
                test_episodes,
                environment,
                name="ppo_scratch_ensemble",
            )
            policy_summaries["ppo_scratch_ensemble"] = _summarize_results(
                "ppo_scratch_ensemble",
                scratch_ensemble_results,
                oracle_rewards,
            )
            policy_summaries["ppo_scratch_ensemble"]["ensemble_size"] = len(
                scratch_models
            )

    ordered_names = (
        "fixed_order",
        "start_service_sweep",
        "topology_first",
        "random",
        "ppo",
        "ppo_scratch",
        "ppo_ensemble",
        "ppo_scratch_ensemble",
        "oracle",
    )
    policy_summaries = {
        name: policy_summaries[name]
        for name in ordered_names
        if name in policy_summaries
    }

    report = {
        "mode": "fixed_split",
        "train_sources": [
            {"dataset": str(dataset), "data_dir": str(data_dir)}
            for dataset, data_dir in zip(train_datasets, train_data_dirs)
        ],
        "test_sources": [
            {"dataset": str(dataset), "data_dir": str(data_dir)}
            for dataset, data_dir in zip(test_datasets, test_data_dirs)
        ],
        "cases": len(test_episodes),
        "incidents": sorted(test_incidents),
        "train_cases": len(train_episodes),
        "train_incidents": sorted(train_incidents),
        "test_cases": len(test_episodes),
        "test_incidents": sorted(test_incidents),
        "max_tool_calls": args.max_tool_calls,
        "call_penalty": args.call_penalty,
        "cost_penalty": args.cost_penalty,
        "seeds": seeds,
        "ensemble_method": "mean_logits" if len(seeds) > 1 else None,
        "ppo_config": {
            **asdict(base_config),
            "deterministic_eval": True,
            "seeds": seeds,
        },
        "baseline_policies": list(POLICIES),
        "train_ppo_runs": train_ppo_runs,
        "policies": policy_summaries,
    }
    if "ppo_scratch" in policies:
        report["train_ppo_scratch_runs"] = train_scratch_runs
    if len(seeds) == 1:
        seed_key = str(seeds[0])
        report["train_ppo_bc"] = train_ppo_runs[seed_key]["bc"]
        report["train_ppo_final_rollout"] = train_ppo_runs[seed_key][
            "final_rollout"
        ]
        if "ppo_scratch" in policies:
            report["train_ppo_scratch_final_rollout"] = train_scratch_runs[
                seed_key
            ]["final_rollout"]
        if args.include_history:
            report["train_ppo_history"] = train_ppo_runs[seed_key].get(
                "history"
            )
    if args.save_model:
        save_path = Path(args.save_model)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if len(models) == 1:
            checkpoint = {
                "state_dict": models[0].state_dict(),
                "config": asdict(base_config),
                "state_dim": models[0].state_dim,
                "action_dim": models[0].action_dim,
                "hidden_size": models[0].hidden_size,
            }
        else:
            checkpoint = {
                "ensemble_state_dicts": [
                    model.state_dict() for model in models
                ],
                "seeds": seeds,
                "config": asdict(base_config),
                "state_dim": models[0].state_dim,
                "action_dim": models[0].action_dim,
                "hidden_size": models[0].hidden_size,
            }
        torch.save(checkpoint, save_path)
        report["saved_model"] = str(save_path)
    return report


def evaluate_ppo(args: argparse.Namespace) -> dict:
    if getattr(args, "train_dataset", None) or getattr(args, "test_dataset", None):
        return _evaluate_fixed_split(args)
    seeds = _parse_seeds(args)
    if len(seeds) > 1:
        raise ValueError(
            "--seeds multi-seed evaluation is supported only in fixed-split mode"
        )
    if getattr(args, "seeds", None) is not None:
        args.seed = seeds[0]
    dataset_paths = args.dataset or [str(DEFAULT_DATASET)]
    data_dirs = args.data_dir or [str(DEFAULT_DATA_DIR)]
    episodes = load_episode_sources(dataset_paths, data_dirs)
    if args.max_tool_calls < 1:
        raise ValueError("--max-tool-calls must be at least 1")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.rollout_episodes < 1:
        raise ValueError("--rollout-episodes must be at least 1")

    environment = IncidentToolEnv(
        data_dirs[0],
        max_tool_calls=args.max_tool_calls,
        call_penalty=args.call_penalty,
        cost_penalty=args.cost_penalty,
    )
    splits = leave_one_incident_out(episodes)
    if len(splits) < 2:
        raise ValueError("PPO held-out evaluation needs at least two incident windows")

    policies = _policies_for(args)
    all_results: dict[str, list[dict]] = {name: [] for name in policies}
    per_fold_metrics: dict[str, dict[str, list[float]]] = {
        name: {
            "mean_evidence_coverage": [],
            "mean_total_reward": [],
            "mean_oracle_gap": [],
        }
        for name in policies
    }
    fold_reports = []

    base_config = PPOConfig(
        hidden_size=args.hidden_size,
        lr=args.lr,
        gamma=args.gamma,
        entropy_coef=args.entropy_coef,
        rollout_episodes=args.rollout_episodes,
        update_epochs=args.update_epochs,
        iterations=args.iterations,
        bc_epochs=args.bc_epochs,
        bc_lr=args.bc_lr,
        seed=args.seed,
    )

    for fold_index, split in enumerate(splits):
        if not split.train:
            raise ValueError(f"Fold {split.name} has no training episodes")
        config = PPOConfig(
            **{
                **asdict(base_config),
                "seed": args.seed + fold_index,
            }
        )
        model, training = train_ppo(split.train, environment, config)
        scratch_model = None
        scratch_training = None
        if "ppo_scratch" in policies:
            scratch_config = PPOConfig(
                **{
                    **asdict(base_config),
                    "bc_epochs": 0,
                    "seed": args.seed + fold_index,
                }
            )
            scratch_model, scratch_training = train_ppo(
                split.train, environment, scratch_config
            )

        oracle_results = _run_policy(args, "oracle", split.test, environment)
        oracle_rewards = {
            item["case_id"]: item["total_reward"] for item in oracle_results
        }
        fold_policies = {}
        for policy_name in policies:
            if policy_name == "oracle":
                results = oracle_results
            elif policy_name == "ppo":
                results = _run_ppo_for_episodes(
                    args, model, split.test, environment
                )
            elif policy_name == "ppo_scratch":
                assert scratch_model is not None
                results = _run_ppo_for_episodes(
                    args, scratch_model, split.test, environment
                )
            else:
                results = _run_policy(args, policy_name, split.test, environment)
            all_results[policy_name].extend(results)
            summary = _summary(results, oracle_rewards)
            fold_policies[policy_name] = summary
            for metric in (
                "mean_evidence_coverage",
                "mean_total_reward",
                "mean_oracle_gap",
            ):
                per_fold_metrics[policy_name][metric].append(summary[metric])
        fold_report = {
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
            "ppo_bc": training["bc"],
            "ppo_final_rollout": training["final_rollout"],
        }
        if scratch_training is not None:
            fold_report["ppo_scratch_final_rollout"] = scratch_training[
                "final_rollout"
            ]
        if args.include_history:
            fold_report["ppo_history"] = training["history"]
        fold_reports.append(fold_report)

    oracle_rewards_all = {
        item["case_id"]: item["total_reward"] for item in all_results["oracle"]
    }
    policy_summaries = {}
    for policy_name in policies:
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

    report = {
        "dataset_sources": [
            {"dataset": str(dataset), "data_dir": str(data_dir)}
            for dataset, data_dir in zip(dataset_paths, data_dirs)
        ],
        "cases": len(episodes),
        "incidents": sorted({episode.case.incident_id for episode in episodes}),
        "max_tool_calls": args.max_tool_calls,
        "call_penalty": args.call_penalty,
        "cost_penalty": args.cost_penalty,
        "ppo_config": {
            **asdict(base_config),
            "fold_seed_rule": "seed + fold_index",
            "deterministic_eval": True,
        },
        "baseline_policies": list(POLICIES),
        "folds": fold_reports,
        "policies": policy_summaries,
    }

    if args.save_model:
        final_config = PPOConfig(**asdict(base_config))
        final_model, final_training = train_ppo(
            episodes,
            environment,
            final_config,
        )
        save_path = Path(args.save_model)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": final_model.state_dict(),
                "config": asdict(final_config),
                "state_dim": final_model.state_dim,
                "action_dim": final_model.action_dim,
                "hidden_size": final_model.hidden_size,
            },
            save_path,
        )
        report["saved_model"] = str(save_path)
        report["final_training_rollout"] = final_training["final_rollout"]

    return report


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    report = evaluate_ppo(args)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
