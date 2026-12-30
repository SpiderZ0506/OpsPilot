"""Harness 环境自检（不需要 API Key）。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import tempfile

from eval.harness.incident_env import (
    CATEGORIES,
    IncidentEpisode,
    IncidentToolEnv,
    ToolAction,
    load_episodes,
)
from eval.harness.features import (
    ACTION_DIM,
    STATE_DIM,
    cross_service_mentions,
    encode_observation,
    unknown_service_tokens,
)
from eval.harness.policies import (
    FixedOrderPolicy,
    OraclePolicy,
    StartServiceSweepPolicy,
    TopologyFirstPolicy,
    optimal_plan,
    run_episode,
)
from eval.harness.procedural import (
    validate_procedural_dataset,
    write_procedural_scenarios,
)
from eval.harness.run_policy_eval import compare_policies, evaluate
from eval.harness.run_split_eval import evaluate_splits
from eval.harness.splits import (
    group_episodes_by_incident,
    leave_one_incident_out,
    validate_grouped_split,
)
from eval.harness.synthesize import write_scenarios
from eval.harness.tests.checkout import CHECKOUT_INCIDENT, checkout_dir
from eval.schemas import IncidentCase

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET = PROJECT_ROOT / "eval" / "datasets" / "incidents.jsonl"


def _checkout_episode() -> IncidentEpisode:
    episodes = load_episodes(DATASET, checkout_dir(), incident_id=CHECKOUT_INCIDENT)
    assert episodes, "checkout incident case missing"
    return episodes[0]


def test_dataset_cases_have_grounded_evidence_specs():
    episodes = load_episodes(DATASET, checkout_dir())
    assert len(episodes) >= 6
    for episode in episodes:
        spec = episode.case.evidence_spec
        assert spec, f"{episode.case.id} missing evidence_spec"
        ids = [unit.id for unit in spec if unit.id]
        assert len(ids) == len(set(ids)), f"{episode.case.id} duplicate unit ids"
        for unit in spec:
            assert unit.category in CATEGORIES
            assert unit.weight > 0


def test_observation_hides_query_and_exposes_structured_features():
    episode = _checkout_episode()
    env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    observation = env.reset(episode)
    assert "query" not in observation
    assert observation["start_service"] == "order-service"
    assert observation["time_range"] == "最近1小时"
    assert observation["discovered_services"] == ["order-service"]
    assert observation["query_status"]["order-service"]["alerts"] == "unqueried"
    assert observation["signals"]["order-service"]["metrics_count"] == 0
    assert observation["action_costs"]["logs"] == 1.2
    assert observation["valid_actions"] == [
        "alerts:order-service",
        "metrics:order-service",
        "logs:order-service",
        "changes:order-service",
        "topology:order-service",
        "stop:-",
    ]

    env_with_query = IncidentToolEnv(checkout_dir(), include_query=True)
    observation_with_query = env_with_query.reset(episode)
    assert observation_with_query["query"] == episode.case.query


def test_grounded_evidence_requires_service_and_keyword():
    episode = _checkout_episode()
    env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    env.reset(episode)

    observation, _, done, info = env.step(
        ToolAction(tool="topology", service="order-service")
    )
    assert not done
    assert set(observation["discovered_services"]) == {
        "gateway-service",
        "inventory-service",
        "order-service",
        "payment-service",
    }
    assert info["new_evidence_units"] == ["topology-call-chain"]
    assert observation["query_status"]["order-service"]["topology"] == "available"
    assert observation["signals"]["order-service"]["topology_neighbors"] == 3

    # 非空结果但服务/关键词不对：不产生 grounded 证据。
    _, reward, _, info = env.step(ToolAction(tool="logs", service="order-service"))
    assert info["new_evidence_units"] == []
    assert info["useful"] is False
    assert reward < 0
    assert env.grounded_evidence_coverage() == 1 / 7

    # payment 日志同时满足服务约束和 JWT 关键词。
    observation, _, _, info = env.step(
        ToolAction(tool="logs", service="payment-service")
    )
    assert info["new_evidence_units"] == ["logs-payment-root"]
    assert info["useful"] is True
    assert observation["query_status"]["payment-service"]["logs"] == "available"
    assert observation["signals"]["payment-service"]["logs_error_count"] == 3
    assert env.grounded_evidence_coverage() == 2 / 7

    # 一次 payment changes 查询可以同时满足两个变更事实单元。
    _, _, _, info = env.step(ToolAction(tool="changes", service="payment-service"))
    assert set(info["new_evidence_units"]) == {
        "changes-payment-deploy",
        "changes-payment-rollback",
    }
    assert env.grounded_evidence_coverage() == 4 / 7
    assert env.satisfied_evidence() == [
        "logs-payment-root",
        "changes-payment-deploy",
        "changes-payment-rollback",
        "topology-call-chain",
    ]


def test_reward_telescopes_to_objective_and_stop_is_free():
    episode = _checkout_episode()
    env = IncidentToolEnv(
        checkout_dir(),
        max_tool_calls=6,
        call_penalty=0.05,
        cost_penalty=0.02,
    )
    env.reset(episode)
    rewards = []
    for action in (
        ToolAction(tool="metrics", service="order-service"),
        ToolAction(tool="alerts", service="order-service"),
    ):
        _, reward, done, _ = env.step(action)
        assert not done
        rewards.append(reward)
    _, stop_reward, done, info = env.step(ToolAction(tool="stop"))
    rewards.append(stop_reward)
    assert done is True
    assert stop_reward == 0.0
    assert info["termination_reason"] == "policy_stop"
    expected = (
        env.grounded_evidence_coverage()
        - env.call_penalty * env.tool_calls
        - env.cost_penalty * env.cumulative_cost
    )
    assert abs(sum(rewards) - expected) < 1e-9
    assert env.valid_actions() == []

    # 预算耗尽的最后一步也不再附加终局覆盖奖励，总分公式保持一致。
    short_env = IncidentToolEnv(checkout_dir(), max_tool_calls=1)
    short_env.reset(episode)
    _, reward, done, info = short_env.step(
        ToolAction(tool="alerts", service="order-service")
    )
    assert done is True
    assert info["termination_reason"] == "tool_budget_exhausted"
    expected_short = (
        short_env.grounded_evidence_coverage()
        - short_env.call_penalty
        - short_env.cost_penalty * short_env.cumulative_cost
    )
    assert abs(reward - expected_short) < 1e-9

    try:
        short_env.step(ToolAction(tool="stop"))
    except RuntimeError:
        pass
    else:
        raise AssertionError("stepping a terminated episode should fail")


def test_topology_discovery_and_action_masking():
    episode = _checkout_episode()
    env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    env.reset(episode)
    start_actions = [action.key for action in env.valid_actions()]
    assert start_actions == [
        "alerts:order-service",
        "metrics:order-service",
        "logs:order-service",
        "changes:order-service",
        "topology:order-service",
        "stop:-",
    ]

    env.step(ToolAction(tool="metrics", service="order-service"))
    try:
        env.step(ToolAction(tool="metrics", service="order-service"))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate action should be masked")
    try:
        env.step(ToolAction(tool="logs", service="payment-service"))
    except ValueError:
        pass
    else:
        raise AssertionError("undiscovered service action should be masked")

    env.step(ToolAction(tool="topology", service="order-service"))
    after_topology = {action.key for action in env.valid_actions()}
    assert "logs:payment-service" in after_topology
    assert "topology:order-service" not in after_topology
    assert "metrics:order-service" not in after_topology
    assert "stop:-" in after_topology


def test_fallback_evidence_spec_uses_evidence_required_keywords():
    episode = _checkout_episode()
    legacy_case = IncidentCase(
        id="legacy-spec-test",
        incident_id=episode.case.incident_id,
        query="分析 order-service 最近1小时的异常",
        root_cause_service="payment-service",
        fault_type="legacy",
        evidence_required={"alerts": ["CheckoutPaymentFailure"]},
    )
    env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    observation = env.reset(IncidentEpisode(legacy_case, checkout_dir()))
    assert observation["start_service"] == "order-service"
    assert env.evidence_units_total == 1
    _, _, _, info = env.step(ToolAction(tool="alerts", service="order-service"))
    assert info["new_evidence_units"] == ["legacy-alerts"]
    assert env.grounded_evidence_coverage() == 1.0


def test_start_service_extraction_uses_replay_services():
    episode = _checkout_episode()
    gateway_case = episode.case.model_copy(
        update={"query": "先看 gateway-service，再看 payment-service 最近1小时的异常"}
    )
    env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    observation = env.reset(IncidentEpisode(gateway_case, checkout_dir()))
    assert observation["start_service"] == "gateway-service"

    bad_case = episode.case.model_copy(update={"query": "分析 foo-service 最近1小时"})
    try:
        env.reset(IncidentEpisode(bad_case, checkout_dir()))
    except ValueError as exc:
        assert "supported" in str(exc)
    else:
        raise AssertionError("unsupported service query should fail")


def test_oracle_separates_from_start_sweep_on_checkout():
    episode = _checkout_episode()
    env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    fixed = run_episode(env, FixedOrderPolicy(), episode)
    sweep = run_episode(env, StartServiceSweepPolicy(), episode)
    oracle_plan = optimal_plan(env, episode)
    oracle = run_episode(env, OraclePolicy(oracle_plan), episode)

    # 旧口径 category_coverage 仍会被“起始服务扫一遍”打满。
    assert sweep["category_coverage"] == 1.0
    assert fixed["category_coverage"] == 1.0
    # 新口径下必须跨服务取证，oracle 才能拿满。
    assert sweep["grounded_evidence_coverage"] < 1.0
    assert fixed["grounded_evidence_coverage"] < 1.0
    assert oracle["grounded_evidence_coverage"] == 1.0
    assert oracle["total_reward"] > sweep["total_reward"]
    assert oracle["total_reward"] > fixed["total_reward"]
    assert fixed["total_reward"] == round(
        fixed["grounded_evidence_coverage"]
        - 0.05 * fixed["tool_calls"]
        - 0.02 * fixed["cumulative_cost"],
        4,
    )


def test_topology_first_policy_uses_topology_and_linked_services():
    episode = _checkout_episode()
    env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    result = run_episode(env, TopologyFirstPolicy(), episode)
    actions = [step["action"] for step in result["trajectory"]]
    assert actions[0] == "topology:order-service"
    assert actions[1] == "alerts:order-service"
    assert "logs:payment-service" in actions
    assert result["grounded_evidence_coverage"] == round(6 / 7, 4)
    assert result["grounded_evidence_coverage"] < 1.0
    assert result["satisfied_evidence"]

    sweep = run_episode(env, StartServiceSweepPolicy(), episode)
    oracle = run_episode(
        env,
        OraclePolicy(optimal_plan(env, episode)),
        episode,
    )
    assert result["grounded_evidence_coverage"] > sweep["grounded_evidence_coverage"]
    assert result["total_reward"] > sweep["total_reward"]
    assert result["total_reward"] < oracle["total_reward"]

    repeat = run_episode(env, TopologyFirstPolicy(), episode)
    assert repeat["total_reward"] == result["total_reward"]


def test_incident_grouped_splits_are_leak_free():
    episodes = load_episodes(DATASET, checkout_dir())
    groups = group_episodes_by_incident(episodes)
    assert list(groups) == sorted(groups)
    assert sum(len(items) for items in groups.values()) == len(episodes)
    splits = leave_one_incident_out(episodes)
    assert len(splits) == len(groups)
    test_case_ids = []
    for split in splits:
        validate_grouped_split(split)
        train_incidents = {item.case.incident_id for item in split.train}
        test_incidents = {item.case.incident_id for item in split.test}
        assert len(test_incidents) == 1
        assert train_incidents.isdisjoint(test_incidents)
        assert len(split.train) + len(split.test) == len(episodes)
        test_case_ids.extend(item.case.id for item in split.test)
    assert sorted(test_case_ids) == sorted(item.case.id for item in episodes)


def test_compare_policies_reports_oracle_gap():
    args = Namespace(
        dataset=str(DATASET),
        data_dir=str(checkout_dir()),
        incident=CHECKOUT_INCIDENT,
        max_tool_calls=6,
        policy="fixed_order",
        compare=True,
        seed=0,
        call_penalty=0.05,
        cost_penalty=0.02,
        output=None,
        include_trajectories=False,
    )
    report = compare_policies(args)
    by_policy = {item["policy"]: item for item in report["policies"]}
    assert list(by_policy) == [
        "fixed_order",
        "start_service_sweep",
        "topology_first",
        "random",
        "oracle",
    ]
    assert by_policy["oracle"]["mean_oracle_gap"] == 0.0
    assert by_policy["oracle"]["mean_evidence_coverage"] == 1.0
    assert (
        by_policy["topology_first"]["mean_evidence_coverage"]
        > by_policy["start_service_sweep"]["mean_evidence_coverage"]
    )
    assert (
        by_policy["topology_first"]["mean_total_reward"]
        < by_policy["oracle"]["mean_total_reward"]
    )
    assert by_policy["topology_first"]["mean_oracle_gap"] > 0
    assert CHECKOUT_INCIDENT in report["incidents"]
    assert CHECKOUT_INCIDENT in by_policy["topology_first"]["by_incident"]


def test_synthetic_scenarios_oracle_solves_all_and_covers_edge_cases():
    with tempfile.TemporaryDirectory() as tmp:
        scenarios_dir = Path(tmp) / "scenarios"
        dataset_path = Path(tmp) / "synthetic.jsonl"
        summary = write_scenarios(scenarios_dir, dataset_path)
        assert summary["cases"] == 13
        episodes = load_episodes(dataset_path, scenarios_dir)
        assert len(episodes) == 13
        assert len({episode.case.incident_id for episode in episodes}) == 13
        service_sets = set()
        report_episode = None
        for episode in episodes:
            env = IncidentToolEnv(scenarios_dir, max_tool_calls=6)
            observation = env.reset(episode)
            assert "query" not in observation
            service_sets.add(tuple(sorted(env.available_services)))
            plan = optimal_plan(env, episode)
            result = run_episode(env, OraclePolicy(plan), episode)
            assert result["grounded_evidence_coverage"] == 1.0, episode.case.id
            assert result["tool_calls"] <= 6
            if episode.case.incident_id == "report-memory-20261215":
                report_episode = episode
        assert len(service_sets) >= 6

        assert report_episode is not None
        env = IncidentToolEnv(scenarios_dir, max_tool_calls=6)
        observation = env.reset(report_episode)
        assert observation["time_range"] == "今天"
        _, _, _, info = env.step(
            ToolAction(tool="changes", service="report-service")
        )
        assert info["result"] is None
        assert env.observation()["query_status"]["report-service"]["changes"] == "empty"


def test_split_eval_uses_grouped_held_out_folds():
    with tempfile.TemporaryDirectory() as tmp:
        scenarios_dir = Path(tmp) / "scenarios"
        dataset_path = Path(tmp) / "synthetic.jsonl"
        write_scenarios(scenarios_dir, dataset_path)
        args = Namespace(
            dataset=[str(dataset_path)],
            data_dir=[str(scenarios_dir)],
            max_tool_calls=6,
            seed=0,
            call_penalty=0.05,
            cost_penalty=0.02,
            output=None,
        )
        report = evaluate_splits(args)
        assert report["cases"] == 13
        assert len(report["incidents"]) == 13
        assert len(report["folds"]) == 13
        for fold in report["folds"]:
            assert len(fold["test_incidents"]) == 1
            assert set(fold["test_incidents"]).isdisjoint(fold["train_incidents"])
            assert fold["train_cases"] + fold["test_cases"] == 13
            assert fold["policies"]["oracle"]["mean_evidence_coverage"] == 1.0
            assert fold["policies"]["oracle"]["mean_oracle_gap"] == 0.0
        for name in (
            "fixed_order",
            "start_service_sweep",
            "topology_first",
            "random",
            "oracle",
        ):
            assert name in report["policies"]
        assert (
            report["policies"]["topology_first"]["mean_evidence_coverage"]
            > report["policies"]["random"]["mean_evidence_coverage"]
        )
        assert report["policies"]["oracle"]["macro_mean_oracle_gap"] == 0.0

        bad_args = Namespace(**vars(args))
        bad_args.dataset = [str(dataset_path), str(dataset_path)]
        bad_args.data_dir = [str(scenarios_dir)]
        try:
            evaluate_splits(bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched dataset/data-dir pairs should fail")


def test_feature_encoding_is_fixed_size_and_uses_observation_only():
    episode = _checkout_episode()
    env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    observation = env.reset(episode)
    actions = env.valid_actions()
    state, action_matrix = encode_observation(observation, actions)
    assert state.shape == (STATE_DIM,)
    assert action_matrix.shape == (len(actions), ACTION_DIM)
    assert state.dtype.name == "float32"
    assert action_matrix.dtype.name == "float32"
    assert "query" not in observation
    stop_index = next(
        index for index, action in enumerate(actions) if action.tool == "stop"
    )
    assert action_matrix[stop_index, 0] == 1.0
    assert action_matrix[stop_index, 1:].sum() == 0.0
    assert cross_service_mentions(observation) == {}

    env.step(ToolAction(tool="topology", service="order-service"))
    env.step(ToolAction(tool="alerts", service="order-service"))
    updated_observation = env.observation()
    assert cross_service_mentions(updated_observation).get("payment-service", 0) > 0

    # 未发现服务名提示：日志提到 payment-service 但尚未发现时，topology 动作特征为 1。
    hint_env = IncidentToolEnv(checkout_dir(), max_tool_calls=6)
    hint_env.reset(episode)
    hint_env.step(ToolAction(tool="logs", service="order-service"))
    hint_observation = hint_env.observation()
    assert "payment-service" in unknown_service_tokens(hint_observation)
    hint_actions = hint_env.valid_actions()
    _, hint_matrix = encode_observation(hint_observation, hint_actions)
    topology_index = next(
        index
        for index, action in enumerate(hint_actions)
        if action.tool == "topology"
    )
    assert hint_matrix[topology_index, -1] == 1.0


def test_ppo_policy_interface_and_training_smoke():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("SKIP test_ppo_policy_interface_and_training_smoke: torch not installed")
        return
    from eval.harness.ppo import EnsemblePPOPolicy, PPOConfig, PPOPolicy, train_ppo

    with tempfile.TemporaryDirectory() as tmp:
        scenarios_dir = Path(tmp) / "scenarios"
        dataset_path = Path(tmp) / "synthetic.jsonl"
        write_scenarios(scenarios_dir, dataset_path)
        episodes = load_episodes(dataset_path, scenarios_dir)
        env = IncidentToolEnv(scenarios_dir, max_tool_calls=6)
        config = PPOConfig(
            iterations=2,
            rollout_episodes=4,
            update_epochs=1,
            hidden_size=16,
            bc_epochs=2,
            seed=0,
        )
        model, training = train_ppo(episodes[:2], env, config)
        assert len(training["history"]) == 2
        assert training["bc"]["bc_examples"] > 0
        assert 0.0 <= training["bc"]["bc_accuracy"] <= 1.0
        assert all(
            "rollout_mean_reward" in item for item in training["history"]
        )
        policy = PPOPolicy(model, deterministic=True)
        first = run_episode(env, policy, episodes[2])
        second = run_episode(env, policy, episodes[2])
        assert first["tool_calls"] >= 1
        assert 0.0 <= first["grounded_evidence_coverage"] <= 1.0
        assert [step["action"] for step in first["trajectory"]] == [
            step["action"] for step in second["trajectory"]
        ]
        assert first["total_reward"] == second["total_reward"]
        ensemble = EnsemblePPOPolicy([model, model], deterministic=True)
        ensemble_result = run_episode(env, ensemble, episodes[2])
        assert [
            step["action"] for step in ensemble_result["trajectory"]
        ] == [step["action"] for step in first["trajectory"]]
        assert ensemble_result["total_reward"] == first["total_reward"]


def test_ppo_eval_report_structure():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("SKIP test_ppo_eval_report_structure: torch not installed")
        return
    from eval.harness.run_ppo_eval import evaluate_ppo

    with tempfile.TemporaryDirectory() as tmp:
        scenarios_dir = Path(tmp) / "scenarios"
        dataset_path = Path(tmp) / "synthetic.jsonl"
        write_scenarios(scenarios_dir, dataset_path)
        args = Namespace(
            dataset=[str(dataset_path)],
            data_dir=[str(scenarios_dir)],
            max_tool_calls=6,
            call_penalty=0.05,
            cost_penalty=0.02,
            iterations=1,
            rollout_episodes=4,
            update_epochs=1,
            hidden_size=8,
            lr=2e-3,
            gamma=1.0,
            entropy_coef=0.01,
            bc_epochs=0,
            bc_lr=1e-2,
            compare_scratch=False,
            seed=0,
            save_model=None,
            output=None,
            include_history=False,
        )
        report = evaluate_ppo(args)
        assert report["cases"] == 13
        assert len(report["folds"]) == 13
        assert "ppo" in report["policies"]
        assert "topology_first" in report["policies"]
        assert report["policies"]["oracle"]["macro_mean_oracle_gap"] == 0.0
        for fold in report["folds"]:
            assert "ppo" in fold["policies"]
            assert set(fold["test_incidents"]).isdisjoint(fold["train_incidents"])


def test_procedural_scenarios_are_deterministic_and_oracle_solvable():
    with tempfile.TemporaryDirectory() as tmp:
        scenarios_dir = Path(tmp) / "scenarios_procedural"
        dataset_path = Path(tmp) / "procedural.jsonl"
        summary = write_procedural_scenarios(
            count=12,
            seed=7,
            output_dir=scenarios_dir,
            dataset_path=dataset_path,
        )
        assert summary["cases"] == 12
        assert summary["incidents"] == 12
        episodes = load_episodes(dataset_path, scenarios_dir)
        assert len(episodes) == 12
        procedural_incidents = {
            episode.case.incident_id for episode in episodes
        }
        assert len(procedural_incidents) == 12
        heldout_incidents = {
            episode.case.incident_id
            for episode in load_episodes(DATASET, checkout_dir())
        }
        assert procedural_incidents.isdisjoint(heldout_incidents)

        dataset_text = dataset_path.read_text(encoding="utf-8")
        second_dir = Path(tmp) / "scenarios_procedural_2"
        second_dataset = Path(tmp) / "procedural_2.jsonl"
        write_procedural_scenarios(
            count=12,
            seed=7,
            output_dir=second_dir,
            dataset_path=second_dataset,
        )
        assert second_dataset.read_text(encoding="utf-8") == dataset_text

        validation = validate_procedural_dataset(
            dataset_path,
            scenarios_dir,
            max_tool_calls=6,
        )
        assert validation["all_oracle_solved"] is True
        assert validation["min_coverage"] == 1.0

        env = IncidentToolEnv(scenarios_dir, max_tool_calls=6)
        for episode in episodes:
            observation = env.reset(episode)
            assert "query" not in observation
            assert episode.case.evidence_spec


def test_ppo_fixed_split_trains_on_procedural_and_tests_disjoint():
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "SKIP test_ppo_fixed_split_trains_on_procedural_and_tests_disjoint: torch not installed"
        )
        return
    from eval.harness.run_ppo_eval import evaluate_ppo

    with tempfile.TemporaryDirectory() as tmp:
        scenarios_dir = Path(tmp) / "scenarios_procedural"
        dataset_path = Path(tmp) / "procedural.jsonl"
        write_procedural_scenarios(
            count=6,
            seed=11,
            output_dir=scenarios_dir,
            dataset_path=dataset_path,
        )
        lines = [
            line for line in dataset_path.read_text(encoding="utf-8").splitlines() if line
        ]
        train_dataset = Path(tmp) / "train.jsonl"
        test_dataset = Path(tmp) / "test.jsonl"
        train_dataset.write_text("\n".join(lines[:4]) + "\n", encoding="utf-8")
        test_dataset.write_text("\n".join(lines[4:]) + "\n", encoding="utf-8")
        args = Namespace(
            dataset=None,
            data_dir=None,
            train_dataset=[str(train_dataset)],
            train_data_dir=[str(scenarios_dir)],
            test_dataset=[str(test_dataset)],
            test_data_dir=[str(scenarios_dir)],
            max_tool_calls=6,
            call_penalty=0.05,
            cost_penalty=0.02,
            iterations=1,
            rollout_episodes=4,
            update_epochs=1,
            hidden_size=8,
            lr=2e-3,
            gamma=1.0,
            entropy_coef=0.01,
            bc_epochs=2,
            bc_lr=1e-2,
            compare_scratch=True,
            seed=0,
            seeds="0,1",
            save_model=None,
            output=None,
            include_history=False,
        )
        report = evaluate_ppo(args)
        assert report["mode"] == "fixed_split"
        assert report["train_cases"] == 4
        assert report["test_cases"] == 2
        assert set(report["train_incidents"]).isdisjoint(
            report["test_incidents"]
        )
        assert report["seeds"] == [0, 1]
        assert report["ensemble_method"] == "mean_logits"
        assert "ppo" in report["policies"]
        assert "ppo_scratch" in report["policies"]
        assert "ppo_ensemble" in report["policies"]
        assert "ppo_scratch_ensemble" in report["policies"]
        assert set(report["policies"]["ppo"]["per_seed"]) == {"0", "1"}
        assert "std_evidence_coverage" in report["policies"]["ppo"]
        assert report["policies"]["ppo_ensemble"]["ensemble_size"] == 2
        assert report["policies"]["oracle"]["mean_oracle_gap"] == 0.0

        bad_args = Namespace(**vars(args))
        bad_args.test_dataset = [str(train_dataset)]
        try:
            evaluate_ppo(bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError("train/test incident leakage should fail")


def test_evaluate_reports_v2_fields():
    args = Namespace(
        dataset=str(DATASET),
        data_dir=str(checkout_dir()),
        incident=CHECKOUT_INCIDENT,
        max_tool_calls=6,
        policy="oracle",
        seed=0,
        call_penalty=0.05,
        cost_penalty=0.02,
        output=None,
        include_trajectories=False,
    )
    report = evaluate(args)
    assert report["policy"] == "oracle"
    assert report["cases"] == 1
    assert report["mean_evidence_coverage"] == 1.0
    assert report["mean_category_coverage"] == 1.0
    assert report["mean_total_reward"] > 0
    result = report["results"][0]
    assert "trajectory" not in result
    assert result["satisfied_evidence"]


def main() -> int:
    tests = [
        test_dataset_cases_have_grounded_evidence_specs,
        test_observation_hides_query_and_exposes_structured_features,
        test_grounded_evidence_requires_service_and_keyword,
        test_reward_telescopes_to_objective_and_stop_is_free,
        test_topology_discovery_and_action_masking,
        test_fallback_evidence_spec_uses_evidence_required_keywords,
        test_start_service_extraction_uses_replay_services,
        test_oracle_separates_from_start_sweep_on_checkout,
        test_topology_first_policy_uses_topology_and_linked_services,
        test_incident_grouped_splits_are_leak_free,
        test_compare_policies_reports_oracle_gap,
        test_synthetic_scenarios_oracle_solves_all_and_covers_edge_cases,
        test_split_eval_uses_grouped_held_out_folds,
        test_feature_encoding_is_fixed_size_and_uses_observation_only,
        test_ppo_policy_interface_and_training_smoke,
        test_ppo_eval_report_structure,
        test_procedural_scenarios_are_deterministic_and_oracle_solvable,
        test_ppo_fixed_split_trains_on_procedural_and_tests_disjoint,
        test_evaluate_reports_v2_fields,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
