"""Ablation study suite for the Hierarchical Neuro-Symbolic Trading Agent.
Compares four configurations:
  1. Full Neuro-Symbolic Agent (PatchTST + FiLM PPO + LangGraph Goal)
  2. Unconditioned RL Agent (Standard MLP + PPO, no goal conditioning)
  3. TWAP baseline (Time-Weighted Average Price)
  4. VWAP baseline (Volume-Weighted Average Price)
Outputs: Sharpe Ratio, Maximum Drawdown (MDD), Implementation Shortfall
savings (bps), and p99 environment latency (μs).
"""
from __future__ import annotations
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from python.agents.ppo import ActorCritic
from python.config import LOBConfig, PPOConfig, PatchTSTConfig
from python.environment.gym_wrapper import LOBTradingEnv
from python.evaluation.backtest import BacktestResult, Backtester, EpisodeMetrics
logger = logging.getLogger(__name__)
class TWAPAgent:
    """Time-Weighted Average Price baseline.
    Splits a target quantity evenly across all available time steps,
    alternating between buy and sell to maintain neutral inventory.
    """
    def __init__(
        self,
        target_qty: int = 100,
        max_steps: int = 1000,
        action_dim: int = 2,
    ) -> None:
        self.target_qty = target_qty
        self.max_steps = max_steps
        self.action_dim = action_dim
        self.qty_per_step = max(1, target_qty // max_steps)
        self._step = 0
    def reset(self) -> None:
        self._step = 0
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Select TWAP action.
        Returns a fixed-size order at the mid-price (zero offset)
        with constant quantity fraction.
        Args:
            obs: Observation vector (unused by TWAP).
        Returns:
            Action array of shape (action_dim,).
        """
        self._step += 1
        size_frac = min(1.0, self.qty_per_step / max(self.target_qty, 1))
        action = np.array([0.0, 2.0 * size_frac - 1.0], dtype=np.float32)
        return action
class VWAPAgent:
    """Volume-Weighted Average Price baseline.
    Allocates execution quantity proportional to estimated volume profile.
    Uses a U-shaped volume profile (high at open/close, low at midday)
    common in equity markets.
    """
    def __init__(
        self,
        target_qty: int = 100,
        max_steps: int = 1000,
        action_dim: int = 2,
    ) -> None:
        self.target_qty = target_qty
        self.max_steps = max_steps
        self.action_dim = action_dim
        self._step = 0
        t = np.linspace(0, 1, max_steps)
        profile = 1.0 + 2.0 * (np.abs(t - 0.5) ** 0.8)
        self.volume_profile = profile / profile.sum()
    def reset(self) -> None:
        self._step = 0
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Select VWAP action.
        Allocates order size proportional to the volume profile at the
        current time step.
        Args:
            obs: Observation vector (used for spread info).
        Returns:
            Action array of shape (action_dim,).
        """
        if self._step < self.max_steps:
            size_frac = self.volume_profile[self._step] * self.max_steps
        else:
            size_frac = 0.01
        size_frac = min(1.0, max(0.0, size_frac))
        self._step += 1
        action = np.array([0.0, 2.0 * size_frac - 1.0], dtype=np.float32)
        return action
class UnconditionedMLPAgent(nn.Module):
    """Unconditioned MLP + PPO agent (no PatchTST, no FiLM, no goal).
    A simple 3-layer MLP mapping raw observations to actions.
    Serves as the ablation control for representation learning
    and goal conditioning.
    """
    def __init__(
        self,
        obs_dim: int = 20,
        action_dim: int = 2,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Select action from the MLP policy.
        Args:
            obs: Observation of shape (obs_dim,).
        Returns:
            Action of shape (action_dim,).
        """
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            action = self.actor(obs_t).squeeze(0).numpy()
        return action
def run_baseline_episodes(
    agent: Any,
    n_episodes: int,
    lob_config: LOBConfig,
    ppo_config: PPOConfig,
) -> BacktestResult:
    """Run a baseline agent through multiple episodes.
    Args:
        agent: Agent with ``reset()`` and ``act(obs)`` methods.
        n_episodes: Number of episodes.
        lob_config: LOB configuration.
        ppo_config: PPO configuration.
    Returns:
        Backtest results.
    """
    result = BacktestResult()
    for ep in range(n_episodes):
        env = LOBTradingEnv(
            config={"lob_config": lob_config, "ppo_config": ppo_config}
        )
        obs, info = env.reset()
        if hasattr(agent, "reset"):
            agent.reset()
        metrics = EpisodeMetrics()
        rewards: List[float] = []
        pnl_curve: List[float] = []
        cumulative_pnl = 0.0
        done = False
        while not done:
            t0 = time.perf_counter()
            action = agent.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            t1 = time.perf_counter()
            metrics.step_latencies_us.append((t1 - t0) * 1e6)
            rewards.append(reward)
            cumulative_pnl += reward
            pnl_curve.append(cumulative_pnl)
            metrics.num_steps += 1
            done = terminated or truncated
        rewards_arr = np.array(rewards) if rewards else np.array([0.0])
        metrics.total_pnl = cumulative_pnl
        metrics.sharpe_ratio = float(
            rewards_arr.mean() / (rewards_arr.std() + 1e-8)
        ) if len(rewards_arr) > 1 else 0.0
        metrics.final_inventory = float(info.get("inventory", 0))
        metrics.implementation_shortfall_bps = float(
            info.get("implementation_shortfall", 0)
        )
        if pnl_curve:
            pnl_arr = np.array(pnl_curve)
            running_max = np.maximum.accumulate(pnl_arr)
            drawdowns = running_max - pnl_arr
            metrics.max_drawdown = float(np.max(drawdowns))
        result.episodes.append(metrics)
    return result
def run_ablation_suite(
    n_episodes: int = 100,
    checkpoint_path: Optional[str] = None,
    goal: Optional[np.ndarray] = None,
    use_wandb: bool = False,
) -> pd.DataFrame:
    """Run the full ablation suite comparing all four configurations.
    Args:
        n_episodes: Number of episodes per configuration.
        checkpoint_path: Path to trained PPO checkpoint.
        goal: Goal vector for the full agent.
        use_wandb: Whether to log results to W&B.
    Returns:
        DataFrame with comparison results.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lob_cfg = LOBConfig()
    ppo_cfg = PPOConfig()
    tst_cfg = PatchTSTConfig()
    if goal is None:
        goal = np.zeros(ppo_cfg.goal_dim, dtype=np.float32)
    results: Dict[str, BacktestResult] = {}
    logger.info("=" * 60)
    logger.info("Running: Full Neuro-Symbolic Agent")
    logger.info("=" * 60)
    actor_critic = ActorCritic(
        obs_dim=lob_cfg.obs_dim,
        ppo_config=ppo_cfg,
        patchtst_config=tst_cfg,
    )
    if checkpoint_path and os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if "actor_critic" in state:
            actor_critic.load_state_dict(state["actor_critic"])
        else:
            actor_critic.load_state_dict(state)
    backtester = Backtester(
        actor_critic=actor_critic,
        lob_config=lob_cfg,
        ppo_config=ppo_cfg,
        patchtst_config=tst_cfg,
        device=device,
        goal=goal,
    )
    results["Full Neuro-Symbolic"] = backtester.run(n_episodes)
    logger.info("=" * 60)
    logger.info("Running: Unconditioned RL Agent")
    logger.info("=" * 60)
    mlp_agent = UnconditionedMLPAgent(
        obs_dim=lob_cfg.obs_dim,
        action_dim=ppo_cfg.action_dim,
        hidden_dim=ppo_cfg.hidden_dim,
    )
    results["Unconditioned RL"] = run_baseline_episodes(
        mlp_agent, n_episodes, lob_cfg, ppo_cfg
    )
    logger.info("=" * 60)
    logger.info("Running: TWAP Baseline")
    logger.info("=" * 60)
    twap = TWAPAgent(
        target_qty=100,
        max_steps=lob_cfg.max_steps,
        action_dim=ppo_cfg.action_dim,
    )
    results["TWAP"] = run_baseline_episodes(twap, n_episodes, lob_cfg, ppo_cfg)
    logger.info("=" * 60)
    logger.info("Running: VWAP Baseline")
    logger.info("=" * 60)
    vwap = VWAPAgent(
        target_qty=100,
        max_steps=lob_cfg.max_steps,
        action_dim=ppo_cfg.action_dim,
    )
    results["VWAP"] = run_baseline_episodes(vwap, n_episodes, lob_cfg, ppo_cfg)
    comparison = _build_comparison_table(results)
    logger.info("\n" + "=" * 80)
    logger.info("ABLATION STUDY RESULTS")
    logger.info("=" * 80)
    logger.info("\n%s", comparison.to_string(index=True, float_format="%.4f"))
    if use_wandb:
        try:
            import wandb
            wandb.init(project="neuro-symbolic-ablation", reinit=True)
            wandb.log({"ablation_results": wandb.Table(dataframe=comparison)})
            for name, result in results.items():
                for metric_name in ["avg_pnl", "avg_sharpe", "avg_mdd", "avg_is_bps", "avg_p99_latency_us"]:
                    wandb.log({f"ablation/{name}/{metric_name}": getattr(result, metric_name)})
            wandb.finish()
        except ImportError:
            logger.warning("wandb not installed, skipping W&B logging.")
    return comparison
def _build_comparison_table(results: Dict[str, BacktestResult]) -> pd.DataFrame:
    """Build a formatted comparison DataFrame from ablation results.
    Args:
        results: Dict mapping configuration name to BacktestResult.
    Returns:
        Formatted comparison DataFrame.
    """
    rows = []
    for name, result in results.items():
        rows.append(
            {
                "Configuration": name,
                "Avg PnL": result.avg_pnl,
                "Sharpe Ratio": result.avg_sharpe,
                "Max Drawdown": result.avg_mdd,
                "IS Savings (bps)": result.avg_is_bps,
                "Goal Adherence": result.avg_goal_adherence,
                "p99 Latency (μs)": result.avg_p99_latency_us,
                "Episodes": result.n_episodes,
            }
        )
    df = pd.DataFrame(rows).set_index("Configuration")
    return df
def main() -> None:
    """Run the ablation suite from the command line."""
    import argparse
    parser = argparse.ArgumentParser(description="Ablation Study Suite")
    parser.add_argument(
        "--episodes", type=int, default=100, help="Episodes per configuration"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to PPO checkpoint"
    )
    parser.add_argument("--wandb", action="store_true", help="Log to W&B")
    parser.add_argument(
        "--output", type=str, default="ablation_results.csv", help="Output CSV path"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    comparison = run_ablation_suite(
        n_episodes=args.episodes,
        checkpoint_path=args.checkpoint,
        use_wandb=args.wandb,
    )
    comparison.to_csv(args.output)
    logger.info("Results saved to %s", args.output)
if __name__ == "__main__":
    main()
