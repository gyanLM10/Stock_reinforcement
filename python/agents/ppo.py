"""Goal-Conditioned PPO Agent with FiLM-modulated Actor-Critic.
Implements:
  - Actor: Maps modulated state z_t → Gaussian policy over [-1,1]^2
    (price offset from mid-price, order size fraction).
  - Critic: Maps z_t → scalar state value V(s).
  - PPO Trainer: GAE computation, clipped surrogate objective, value loss,
    entropy bonus, and W&B metrics logging.
  - Reward function: R_t = PnL_t - λ·q_t² - β·(1 - cos(g, h_t))
"""
from __future__ import annotations
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
from python.agents.film import FiLMLayer
from python.config import PPOConfig, PatchTSTConfig, TrainingConfig
from python.representation.patch_tst import PatchTSTEncoder
logger = logging.getLogger(__name__)
@dataclass
class RolloutSample:
    """A single transition stored in the rollout buffer."""
    obs: np.ndarray  
    market_features: np.ndarray  
    action: np.ndarray  
    log_prob: float
    reward: float
    value: float
    done: bool
    goal: np.ndarray  
class RolloutBuffer:
    """Fixed-size buffer collecting transitions for PPO updates.
    Stores trajectories and computes GAE advantages when ``compute_gae``
    is called after the rollout is complete.
    """
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.samples: List[RolloutSample] = []
        self.advantages: np.ndarray = np.array([])
        self.returns: np.ndarray = np.array([])
    def add(self, sample: RolloutSample) -> None:
        """Add a transition to the buffer."""
        self.samples.append(sample)
    def is_full(self) -> bool:
        """Check if buffer has reached capacity."""
        return len(self.samples) >= self.capacity
    def compute_gae(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute Generalized Advantage Estimation.
        Args:
            last_value: Bootstrap value V(s_{T+1}) for incomplete episodes.
            gamma: Discount factor.
            gae_lambda: GAE λ parameter.
        """
        n = len(self.samples)
        self.advantages = np.zeros(n, dtype=np.float32)
        self.returns = np.zeros(n, dtype=np.float32)
        gae = 0.0
        next_value = last_value
        for t in reversed(range(n)):
            sample = self.samples[t]
            mask = 0.0 if sample.done else 1.0
            delta = sample.reward + gamma * next_value * mask - sample.value
            gae = delta + gamma * gae_lambda * mask * gae
            self.advantages[t] = gae
            self.returns[t] = gae + sample.value
            next_value = sample.value
    def get_batches(
        self, batch_size: int
    ) -> List[Dict[str, torch.Tensor]]:
        """Split buffer into randomized mini-batches.
        Args:
            batch_size: Number of samples per mini-batch.
        Returns:
            List of dicts, each containing batched tensors.
        """
        n = len(self.samples)
        indices = np.random.permutation(n)
        batches: List[Dict[str, torch.Tensor]] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_idx = indices[start:end]
            batch = {
                "obs": torch.tensor(
                    np.array([self.samples[i].obs for i in batch_idx]),
                    dtype=torch.float32,
                ),
                "market_features": torch.tensor(
                    np.array([self.samples[i].market_features for i in batch_idx]),
                    dtype=torch.float32,
                ),
                "actions": torch.tensor(
                    np.array([self.samples[i].action for i in batch_idx]),
                    dtype=torch.float32,
                ),
                "old_log_probs": torch.tensor(
                    np.array([self.samples[i].log_prob for i in batch_idx]),
                    dtype=torch.float32,
                ),
                "advantages": torch.tensor(
                    self.advantages[batch_idx], dtype=torch.float32
                ),
                "returns": torch.tensor(
                    self.returns[batch_idx], dtype=torch.float32
                ),
                "goals": torch.tensor(
                    np.array([self.samples[i].goal for i in batch_idx]),
                    dtype=torch.float32,
                ),
            }
            batches.append(batch)
        return batches
    def clear(self) -> None:
        """Reset the buffer."""
        self.samples.clear()
        self.advantages = np.array([])
        self.returns = np.array([])
class ActorCritic(nn.Module):
    """Goal-conditioned Actor-Critic with PatchTST backbone and FiLM modulation.
    Architecture:
        1. PatchTST encoder maps market time-series → embedding e_t
        2. FiLM layer modulates e_t with goal vector g → z_t
        3. Actor MLP: z_t + obs → (μ, σ) Gaussian policy
        4. Critic MLP: z_t + obs → V(s) scalar
    """
    def __init__(
        self,
        obs_dim: int,
        ppo_config: PPOConfig,
        patchtst_config: PatchTSTConfig,
        encoder: Optional[PatchTSTEncoder] = None,
    ) -> None:
        """Initialize the ActorCritic network.
        Args:
            obs_dim: Dimensionality of the LOB observation vector.
            ppo_config: PPO hyperparameters.
            patchtst_config: PatchTST encoder configuration.
            encoder: Optional pre-trained encoder (will be created if None).
        """
        super().__init__()
        self.ppo_config = ppo_config
        self.obs_dim = obs_dim
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = PatchTSTEncoder(
                seq_length=patchtst_config.seq_length,
                patch_size=patchtst_config.patch_size,
                stride=patchtst_config.stride,
                n_channels=patchtst_config.n_channels,
                d_model=patchtst_config.d_model,
                n_heads=patchtst_config.n_heads,
                n_layers=patchtst_config.n_layers,
                d_ff=patchtst_config.d_ff,
                dropout=patchtst_config.dropout,
            )
        d_model = patchtst_config.d_model
        self.film = FiLMLayer(
            goal_dim=ppo_config.goal_dim,
            feature_dim=d_model,
            hidden_dim=ppo_config.hidden_dim,
        )
        combined_dim = d_model + obs_dim
        self.actor_backbone = nn.Sequential(
            nn.Linear(combined_dim, ppo_config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(ppo_config.hidden_dim),
            nn.Linear(ppo_config.hidden_dim, ppo_config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(ppo_config.hidden_dim),
        )
        self.actor_mean = nn.Linear(ppo_config.hidden_dim, ppo_config.action_dim)
        self.actor_log_std = nn.Parameter(
            torch.full((ppo_config.action_dim,), ppo_config.log_std_init)
        )
        self.critic = nn.Sequential(
            nn.Linear(combined_dim, ppo_config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(ppo_config.hidden_dim),
            nn.Linear(ppo_config.hidden_dim, ppo_config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(ppo_config.hidden_dim),
            nn.Linear(ppo_config.hidden_dim, 1),
        )
        self._init_weights()
    def _init_weights(self) -> None:
        """Initialize actor mean head with small weights for stable initial actions."""
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.zeros_(self.actor_mean.bias)
    def forward(
        self,
        obs: torch.Tensor,
        market_features: torch.Tensor,
        goal: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass producing action distribution and value estimate.
        Args:
            obs: LOB observations of shape ``(B, obs_dim)``.
            market_features: Time-series window of shape ``(B, C, L)``.
            goal: Goal vector of shape ``(B, goal_dim)`` in ``[-1, 1]``.
        Returns:
            Tuple of (action_mean, action_log_std, value).
        """
        embedding = self.encoder.get_embedding(market_features)  
        z = self.film(embedding, goal)  
        combined = torch.cat([z, obs], dim=-1)  
        actor_features = self.actor_backbone(combined)
        action_mean = torch.tanh(self.actor_mean(actor_features))  
        value = self.critic(combined).squeeze(-1)
        return action_mean, self.actor_log_std, value
    def get_action_and_value(
        self,
        obs: torch.Tensor,
        market_features: torch.Tensor,
        goal: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action and compute its log-probability and value.
        If ``action`` is provided, computes log-prob of that action instead
        of sampling a new one (used during PPO update).
        Args:
            obs: LOB observations ``(B, obs_dim)``.
            market_features: Time-series ``(B, C, L)``.
            goal: Goal vector ``(B, goal_dim)``.
            action: Optional pre-selected action ``(B, action_dim)``.
        Returns:
            Tuple of (action, log_prob, entropy, value).
        """
        mean, log_std, value = self.forward(obs, market_features, goal)
        std = log_std.exp().expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
            action = torch.clamp(action, -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value
def compute_reward(
    step_pnl: float,
    inventory: float,
    goal: np.ndarray,
    behavior_vector: np.ndarray,
    lambda_inv: float = 0.001,
    beta_goal: float = 0.01,
) -> float:
    """Compute the shaped reward with risk and goal-alignment penalties.
    R_t = PnL_t - λ·q_t² - β·(1 - cos(g, h_t))
    Args:
        step_pnl: Incremental profit/loss this step.
        inventory: Current agent inventory q_t.
        goal: LLM goal vector g of shape ``(k,)``.
        behavior_vector: Current portfolio behavior vector h_t of shape ``(k,)``.
        lambda_inv: Inventory risk penalty coefficient.
        beta_goal: Goal alignment penalty coefficient.
    Returns:
        Scalar reward.
    """
    inventory_penalty = lambda_inv * inventory ** 2
    g_norm = np.linalg.norm(goal)
    h_norm = np.linalg.norm(behavior_vector)
    if g_norm > 1e-8 and h_norm > 1e-8:
        cosine_sim = float(np.dot(goal, behavior_vector) / (g_norm * h_norm))
    else:
        cosine_sim = 1.0  
    goal_penalty = beta_goal * (1.0 - cosine_sim)
    reward = step_pnl - inventory_penalty - goal_penalty
    return reward
def compute_behavior_vector(
    inventory: float,
    realized_pnl: float,
    time_remaining: float,
    goal_dim: int = 3,
) -> np.ndarray:
    """Compute the agent's current behavior vector h_t.
    The behavior vector captures the agent's execution style in the same
    space as the goal vector for cosine similarity comparison.
    Components (mapped to [-1, 1]):
      [0] Realized volatility proxy (|inventory changes| normalized)
      [1] Inventory direction: sign(inventory) × min(|inventory|/50, 1)
      [2] Urgency: 1 - time_remaining (higher = more urgent)
    Args:
        inventory: Current inventory position.
        realized_pnl: Cumulative realized PnL.
        time_remaining: Fraction of time remaining in [0, 1].
        goal_dim: Dimensionality of the behavior vector.
    Returns:
        Behavior vector h_t of shape ``(goal_dim,)`` in ``[-1, 1]``.
    """
    h = np.zeros(goal_dim, dtype=np.float32)
    h[0] = float(np.tanh(realized_pnl / 1000.0))
    h[1] = float(np.sign(inventory) * min(abs(inventory) / 50.0, 1.0))
    h[2] = float(np.clip(1.0 - time_remaining, -1.0, 1.0))
    return h
class PPOTrainer:
    """Proximal Policy Optimization trainer with clipped surrogate objective.
    Handles the full training loop: rollout collection, GAE computation,
    PPO updates over mini-batches, and metrics logging.
    """
    def __init__(
        self,
        actor_critic: ActorCritic,
        ppo_config: PPOConfig,
        training_config: TrainingConfig,
        device: torch.device,
        use_wandb: bool = True,
    ) -> None:
        """Initialize the PPO trainer.
        Args:
            actor_critic: The ActorCritic network.
            ppo_config: PPO hyperparameters.
            training_config: Training pipeline configuration.
            device: Compute device.
            use_wandb: Whether to log to Weights & Biases.
        """
        self.actor_critic = actor_critic.to(device)
        self.ppo_config = ppo_config
        self.training_config = training_config
        self.device = device
        self.use_wandb = use_wandb
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(),
            lr=ppo_config.lr,
            eps=1e-5,
        )
        self.buffer = RolloutBuffer(training_config.rollout_length)
        self.total_steps = 0
        self.update_count = 0
        if self.use_wandb:
            try:
                import wandb
                self._wandb = wandb
            except ImportError:
                logger.warning("wandb not installed.")
                self.use_wandb = False
    def update(self) -> Dict[str, float]:
        """Perform a PPO update using the current rollout buffer.
        Runs ``n_epochs`` passes over the buffer, each time splitting into
        mini-batches and optimizing the clipped surrogate objective.
        Returns:
            Dictionary of training metrics.
        """
        metrics: Dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }
        n_updates = 0
        adv = self.buffer.advantages
        adv_mean = adv.mean()
        adv_std = adv.std() + 1e-8
        self.buffer.advantages = (adv - adv_mean) / adv_std
        for _epoch in range(self.training_config.n_epochs):
            batches = self.buffer.get_batches(self.training_config.batch_size)
            for batch in batches:
                obs = batch["obs"].to(self.device)
                market_features = batch["market_features"].to(self.device)
                actions = batch["actions"].to(self.device)
                old_log_probs = batch["old_log_probs"].to(self.device)
                advantages = batch["advantages"].to(self.device)
                returns = batch["returns"].to(self.device)
                goals = batch["goals"].to(self.device)
                _, new_log_probs, entropy, values = (
                    self.actor_critic.get_action_and_value(
                        obs, market_features, goals, action=actions
                    )
                )
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - self.ppo_config.clip_epsilon,
                        1.0 + self.ppo_config.clip_epsilon,
                    )
                    * advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values, returns)
                entropy_loss = -entropy.mean()
                total_loss = (
                    policy_loss
                    + self.ppo_config.value_loss_coeff * value_loss
                    + self.ppo_config.entropy_coeff * entropy_loss
                )
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(),
                    self.ppo_config.max_grad_norm,
                )
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - ratio.log()).mean().item()
                    clip_frac = (
                        ((ratio - 1.0).abs() > self.ppo_config.clip_epsilon)
                        .float()
                        .mean()
                        .item()
                    )
                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += -entropy_loss.item()
                metrics["approx_kl"] += approx_kl
                metrics["clip_fraction"] += clip_frac
                n_updates += 1
        for key in metrics:
            metrics[key] /= max(n_updates, 1)
        self.update_count += 1
        return metrics
    def log_metrics(
        self,
        metrics: Dict[str, float],
        episode_rewards: List[float],
        sps: float,
        goal_adherence: float,
    ) -> None:
        """Log training metrics to console and W&B.
        Args:
            metrics: PPO update metrics dict.
            episode_rewards: List of episode total rewards.
            sps: Steps per second throughput.
            goal_adherence: Average cosine goal adherence score.
        """
        avg_reward = np.mean(episode_rewards) if episode_rewards else 0.0
        value_loss_r2 = max(0.0, 1.0 - metrics["value_loss"])
        log_data = {
            "train/policy_loss": metrics["policy_loss"],
            "train/value_loss": metrics["value_loss"],
            "train/value_loss_r2": value_loss_r2,
            "train/entropy": metrics["entropy"],
            "train/approx_kl": metrics["approx_kl"],
            "train/clip_fraction": metrics["clip_fraction"],
            "train/avg_episode_reward": avg_reward,
            "train/steps_per_second": sps,
            "train/goal_adherence": goal_adherence,
            "train/total_steps": self.total_steps,
            "train/update": self.update_count,
        }
        logger.info(
            "Update %d | Steps: %d | SPS: %.0f | Reward: %.4f | "
            "Policy Loss: %.4f | Value Loss: %.4f | Entropy: %.4f | "
            "KL: %.4f | Goal Adherence: %.4f",
            self.update_count,
            self.total_steps,
            sps,
            avg_reward,
            metrics["policy_loss"],
            metrics["value_loss"],
            metrics["entropy"],
            metrics["approx_kl"],
            goal_adherence,
        )
        if self.use_wandb:
            self._wandb.log(log_data, step=self.total_steps)
    def save_checkpoint(self, path: str) -> None:
        """Save a training checkpoint.
        Args:
            path: File path for the checkpoint.
        """
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(
            {
                "actor_critic": self.actor_critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "total_steps": self.total_steps,
                "update_count": self.update_count,
            },
            path,
        )
        logger.info("Checkpoint saved to %s", path)
    def load_checkpoint(self, path: str) -> None:
        """Load a training checkpoint.
        Args:
            path: Path to the checkpoint file.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.actor_critic.load_state_dict(checkpoint["actor_critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.total_steps = checkpoint["total_steps"]
        self.update_count = checkpoint["update_count"]
        logger.info("Checkpoint loaded from %s (step %d)", path, self.total_steps)
