"""Small PPO actor-critic for the incident tool-selection Harness.

The policy scores each masked candidate action with a shared MLP over
fixed-size state/action features (``features.py``). It trains with clipped PPO
on deterministic replay episodes and exposes the same ``ToolPolicy`` interface
for evaluation against baselines and the exact oracle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from eval.harness.features import ACTION_DIM, STATE_DIM, encode_observation
from eval.harness.incident_env import (
    IncidentEpisode,
    IncidentToolEnv,
    ToolAction,
)


@dataclass
class PPOConfig:
    hidden_size: int = 64
    lr: float = 2e-3
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    rollout_episodes: int = 48
    update_epochs: int = 6
    minibatch_size: int = 64
    iterations: int = 30
    bc_epochs: int = 0
    bc_lr: float = 1e-2
    seed: int = 0


class ActorCritic(nn.Module):
    """Shared action scorer over candidate actions + state value head."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden_size: int = 64,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.actor = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(module.bias)
        # Small output layers keep the initial policy near-uniform / value near 0.
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=0.1)

    def forward(
        self,
        state: torch.Tensor,
        action_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """state [B,S], action_features [B,N,A] -> logits [B,N], value [B]."""
        batch, num_actions, _ = action_features.shape
        expanded_state = state.unsqueeze(1).expand(batch, num_actions, self.state_dim)
        actor_input = torch.cat([expanded_state, action_features], dim=-1)
        logits = self.actor(actor_input).squeeze(-1)
        value = self.critic(state).squeeze(-1)
        return logits, value


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


class PPOPolicy:
    """ToolPolicy wrapper around a trained ActorCritic."""

    def __init__(
        self,
        model: ActorCritic,
        *,
        name: str = "ppo",
        deterministic: bool = True,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.name = name
        self.deterministic = deterministic
        self._rng = np.random.default_rng(seed)

    def choose(self, observation: dict, actions: list[ToolAction]) -> ToolAction:
        if not actions:
            raise ValueError("No actions are available")
        state_features, action_matrix = encode_observation(observation, actions)
        state_tensor = torch.from_numpy(state_features).unsqueeze(0)
        action_tensor = torch.from_numpy(action_matrix).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.model(state_tensor, action_tensor)
        logits = logits[0]
        if self.deterministic:
            index = int(torch.argmax(logits).item())
        else:
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            index = int(self._rng.choice(len(actions), p=probs))
        return actions[index]


class EnsemblePPOPolicy:
    """Average candidate-action logits from multiple PPO models before choosing.

    Each model is an ``ActorCritic`` trained with a different seed. At inference
    we average the raw logits over the same valid action set and apply greedy
    argmax (or categorical sampling if ``deterministic=False``).
    """

    def __init__(
        self,
        models: list[ActorCritic],
        *,
        name: str = "ppo_ensemble",
        deterministic: bool = True,
        seed: int = 0,
    ) -> None:
        if not models:
            raise ValueError("EnsemblePPOPolicy requires at least one model")
        self.models = list(models)
        self.name = name
        self.deterministic = deterministic
        self._rng = np.random.default_rng(seed)

    def choose(self, observation: dict, actions: list[ToolAction]) -> ToolAction:
        if not actions:
            raise ValueError("No actions are available")
        state_features, action_matrix = encode_observation(observation, actions)
        state_tensor = torch.from_numpy(state_features).unsqueeze(0)
        action_tensor = torch.from_numpy(action_matrix).unsqueeze(0)
        logits_list = []
        with torch.no_grad():
            for model in self.models:
                logits, _ = model(state_tensor, action_tensor)
                logits_list.append(logits[0])
            mean_logits = torch.stack(logits_list, dim=0).mean(dim=0)
        if self.deterministic:
            index = int(torch.argmax(mean_logits).item())
        else:
            probs = torch.softmax(mean_logits, dim=-1).cpu().numpy()
            index = int(self._rng.choice(len(actions), p=probs))
        return actions[index]


def _compute_gae(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    gamma: float,
    gae_lambda: float,
) -> tuple[list[float], list[float]]:
    advantages = [0.0] * len(rewards)
    returns = [0.0] * len(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(values) else 0.0
        nonterminal = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[t] = gae
        returns[t] = gae + values[t]
    return advantages, returns


def _pad_action_features(
    action_features: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    max_actions = max(features.shape[0] for features in action_features)
    batch = len(action_features)
    feature_dim = action_features[0].shape[1]
    padded = np.zeros((batch, max_actions, feature_dim), dtype=np.float32)
    mask = np.zeros((batch, max_actions), dtype=bool)
    for index, features in enumerate(action_features):
        count = features.shape[0]
        padded[index, :count] = features
        mask[index, :count] = True
    return padded, mask


def collect_oracle_examples(
    episodes: list[IncidentEpisode],
    environment: IncidentToolEnv,
    *,
    gamma: float = 1.0,
) -> list[dict[str, Any]]:
    """Collect (state, candidate actions, oracle action index, return) examples."""
    from eval.harness.policies import optimal_plan

    examples: list[dict[str, Any]] = []
    for episode in episodes:
        plan = optimal_plan(environment, episode)
        observation = environment.reset(episode)
        trajectory: list[tuple[np.ndarray, np.ndarray, int, float, bool]] = []
        done = False
        for action in plan:
            actions = environment.valid_actions()
            valid_keys = [candidate.key for candidate in actions]
            if action.key not in valid_keys:
                break
            action_index = valid_keys.index(action.key)
            state_vec, action_matrix = encode_observation(observation, actions)
            next_observation, reward, done, _info = environment.step(action)
            trajectory.append(
                (state_vec, action_matrix, action_index, float(reward), bool(done))
            )
            observation = next_observation
            if done:
                break
        if not done:
            actions = environment.valid_actions()
            stop_index = next(
                (index for index, candidate in enumerate(actions) if candidate.tool == "stop"),
                None,
            )
            if stop_index is not None:
                state_vec, action_matrix = encode_observation(observation, actions)
                _next, reward, done, _info = environment.step(actions[stop_index])
                trajectory.append(
                    (state_vec, action_matrix, stop_index, float(reward), bool(done))
                )
        returns = [0.0] * len(trajectory)
        running_return = 0.0
        for index in reversed(range(len(trajectory))):
            running_return = trajectory[index][3] + gamma * running_return
            returns[index] = running_return
        for index, (state_vec, action_matrix, action_index, _reward, _done) in enumerate(
            trajectory
        ):
            examples.append(
                {
                    "state": state_vec,
                    "action_features": action_matrix,
                    "action_index": action_index,
                    "return": returns[index],
                }
            )
    return examples


def _behavior_clone(
    model: ActorCritic,
    episodes: list[IncidentEpisode],
    environment: IncidentToolEnv,
    cfg: PPOConfig,
) -> dict[str, Any]:
    examples = collect_oracle_examples(
        episodes,
        environment,
        gamma=cfg.gamma,
    )
    if not examples:
        return {"bc_examples": 0, "bc_epochs": cfg.bc_epochs, "bc_loss": None, "bc_accuracy": None}
    states = np.stack([example["state"] for example in examples])
    action_features = [example["action_features"] for example in examples]
    padded_actions, action_mask = _pad_action_features(action_features)
    states_t = torch.from_numpy(states)
    actions_t = torch.from_numpy(padded_actions)
    mask_t = torch.from_numpy(action_mask)
    targets_t = torch.tensor(
        [example["action_index"] for example in examples],
        dtype=torch.long,
    )
    returns_t = torch.tensor(
        [example["return"] for example in examples],
        dtype=torch.float32,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.bc_lr)
    for _epoch in range(cfg.bc_epochs):
        logits, values = model(states_t, actions_t)
        masked_logits = logits.masked_fill(~mask_t, -1e9)
        ce_loss = F.cross_entropy(masked_logits, targets_t)
        value_loss = F.mse_loss(values, returns_t)
        loss = ce_loss + cfg.value_coef * value_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()
    with torch.no_grad():
        logits, values = model(states_t, actions_t)
        masked_logits = logits.masked_fill(~mask_t, -1e9)
        final_loss = float(F.cross_entropy(masked_logits, targets_t).item())
        accuracy = float(
            (torch.argmax(masked_logits, dim=-1) == targets_t).float().mean().item()
        )
    return {
        "bc_examples": len(examples),
        "bc_epochs": cfg.bc_epochs,
        "bc_loss": round(final_loss, 4),
        "bc_accuracy": round(accuracy, 4),
    }


def train_ppo(
    train_episodes: list[IncidentEpisode],
    environment: IncidentToolEnv,
    config: PPOConfig | None = None,
    *,
    progress: bool = False,
) -> tuple[ActorCritic, dict[str, Any]]:
    """Train a small PPO policy on replay episodes; returns (model, history)."""
    if not train_episodes:
        raise ValueError("train_episodes must not be empty")
    cfg = config or PPOConfig()
    set_seed(cfg.seed)
    model = ActorCritic(hidden_size=cfg.hidden_size)
    bc_stats: dict[str, Any] | None = None
    if cfg.bc_epochs > 0:
        bc_stats = _behavior_clone(model, train_episodes, environment, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(cfg.seed)

    history: list[dict[str, Any]] = []
    for iteration in range(cfg.iterations):
        states: list[np.ndarray] = []
        action_batches: list[np.ndarray] = []
        action_indices: list[int] = []
        old_log_probs: list[float] = []
        returns_batch: list[float] = []
        advantages_batch: list[float] = []
        rollout_rewards: list[float] = []
        rollout_coverages: list[float] = []
        rollout_tool_calls: list[float] = []

        for _ in range(cfg.rollout_episodes):
            episode = train_episodes[int(rng.integers(len(train_episodes)))]
            observation = environment.reset(episode)
            episode_states: list[np.ndarray] = []
            episode_actions: list[np.ndarray] = []
            episode_indices: list[int] = []
            episode_log_probs: list[float] = []
            rewards: list[float] = []
            values: list[float] = []
            dones: list[bool] = []

            for _step in range(environment.max_tool_calls + 2):
                actions = environment.valid_actions()
                if not actions:
                    break
                state_vec, action_matrix = encode_observation(observation, actions)
                with torch.no_grad():
                    logits, value = model(
                        torch.from_numpy(state_vec).unsqueeze(0),
                        torch.from_numpy(action_matrix).unsqueeze(0),
                    )
                distribution = Categorical(logits=logits[0])
                action_index = int(distribution.sample().item())
                log_prob = float(
                    distribution.log_prob(torch.tensor(action_index)).item()
                )
                action = actions[action_index]
                next_observation, reward, done, _info = environment.step(action)
                episode_states.append(state_vec)
                episode_actions.append(action_matrix)
                episode_indices.append(action_index)
                episode_log_probs.append(log_prob)
                rewards.append(float(reward))
                values.append(float(value.item()))
                dones.append(bool(done))
                observation = next_observation
                if done:
                    break

            episode_advantages, episode_returns = _compute_gae(
                rewards,
                values,
                dones,
                cfg.gamma,
                cfg.gae_lambda,
            )
            states.extend(episode_states)
            action_batches.extend(episode_actions)
            action_indices.extend(episode_indices)
            old_log_probs.extend(episode_log_probs)
            returns_batch.extend(episode_returns)
            advantages_batch.extend(episode_advantages)
            rollout_rewards.append(sum(rewards))
            rollout_coverages.append(environment.grounded_evidence_coverage())
            rollout_tool_calls.append(float(environment.tool_calls))

        if not states:
            raise RuntimeError("PPO rollout collected no transitions")

        state_array = np.stack(states)
        padded_actions, action_mask = _pad_action_features(action_batches)
        states_t = torch.from_numpy(state_array)
        actions_t = torch.from_numpy(padded_actions)
        mask_t = torch.from_numpy(action_mask)
        indices_t = torch.tensor(action_indices, dtype=torch.long)
        old_log_prob_t = torch.tensor(old_log_probs, dtype=torch.float32)
        returns_t = torch.tensor(returns_batch, dtype=torch.float32)
        advantages_t = torch.tensor(advantages_batch, dtype=torch.float32)
        if len(advantages_t) > 1:
            advantages_t = (advantages_t - advantages_t.mean()) / (
                advantages_t.std(unbiased=False) + 1e-8
            )

        epoch_policy_losses = []
        epoch_value_losses = []
        epoch_entropies = []
        batch_size = len(action_indices)
        for _epoch in range(cfg.update_epochs):
            permutation = torch.randperm(batch_size)
            for start in range(0, batch_size, cfg.minibatch_size):
                batch_indices = permutation[start : start + cfg.minibatch_size]
                logits, values = model(
                    states_t[batch_indices],
                    actions_t[batch_indices],
                )
                logits = logits.masked_fill(~mask_t[batch_indices], -1e9)
                log_probs_all = torch.log_softmax(logits, dim=-1)
                selected_log_probs = log_probs_all.gather(
                    1, indices_t[batch_indices].unsqueeze(1)
                ).squeeze(1)
                probabilities = log_probs_all.exp()
                entropy = -(probabilities * log_probs_all).sum(dim=-1).mean()
                ratio = torch.exp(
                    selected_log_probs - old_log_prob_t[batch_indices]
                )
                advantages = advantages_t[batch_indices]
                surr1 = ratio * advantages
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - cfg.clip_epsilon,
                        1.0 + cfg.clip_epsilon,
                    )
                    * advantages
                )
                policy_loss = -torch.minimum(surr1, surr2).mean()
                value_loss = F.mse_loss(values, returns_t[batch_indices])
                loss = (
                    policy_loss
                    + cfg.value_coef * value_loss
                    - cfg.entropy_coef * entropy
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                epoch_policy_losses.append(float(policy_loss.item()))
                epoch_value_losses.append(float(value_loss.item()))
                epoch_entropies.append(float(entropy.item()))

        record = {
            "iteration": iteration + 1,
            "rollout_mean_reward": round(
                float(np.mean(rollout_rewards)), 4
            ),
            "rollout_mean_coverage": round(
                float(np.mean(rollout_coverages)), 4
            ),
            "rollout_mean_tool_calls": round(
                float(np.mean(rollout_tool_calls)), 4
            ),
            "policy_loss": round(float(np.mean(epoch_policy_losses)), 4),
            "value_loss": round(float(np.mean(epoch_value_losses)), 4),
            "entropy": round(float(np.mean(epoch_entropies)), 4),
        }
        history.append(record)
        if progress:
            print(record)

    return model, {
        "config": asdict(cfg),
        "bc": bc_stats,
        "history": history,
        "final_rollout": history[-1] if history else None,
    }
