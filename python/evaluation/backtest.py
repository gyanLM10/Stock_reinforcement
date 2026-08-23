"""Backtesting engine for the trained PPO trading agent.
Runs the agent through historical tick data (or synthetic simulations)
and computes key performance metrics:
  - Sharpe Ratio
  - Maximum Drawdown (MDD)
  - Implementation Shortfall (basis points)
  - p99 Environment Latency (μs)
"""
from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from python.agents.ppo import ActorCritic, compute_behavior_vector
from python.config import LOBConfig, PPOConfig, PatchTSTConfig
from python.environment.gym_wrapper import LOBTradingEnv
logger = logging.getLogger(__name__)
@dataclass
class EpisodeMetrics:
    """Metrics from a single backtesting episode."""
    total_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    implementation_shortfall_bps: float = 0.0
    final_inventory: float = 0.0
    avg_goal_adherence: float = 0.0
    num_steps: int = 0
    step_latencies_us: List[float] = field(default_factory=list)
    @property
    def p99_latency_us(self) -> float:
        """99th percentile step latency in microseconds."""
        if not self.step_latencies_us:
            return 0.0
        return float(np.percentile(self.step_latencies_us, 99))
    @property
    def mean_latency_us(self) -> float:
        """Mean step latency in microseconds."""
        if not self.step_latencies_us:
            return 0.0
        return float(np.mean(self.step_latencies_us))
@dataclass
class BacktestResult:
    """Aggregate backtesting results across multiple episodes."""
    episodes: List[EpisodeMetrics] = field(default_factory=list)
    @property
    def n_episodes(self) -> int:
        return len(self.episodes)
    @property
    def avg_pnl(self) -> float:
        return float(np.mean([e.total_pnl for e in self.episodes])) if self.episodes else 0.0
    @property
    def avg_sharpe(self) -> float:
        return float(np.mean([e.sharpe_ratio for e in self.episodes])) if self.episodes else 0.0
    @property
    def avg_mdd(self) -> float:
        return float(np.mean([e.max_drawdown for e in self.episodes])) if self.episodes else 0.0
    @property
    def avg_is_bps(self) -> float:
        return float(np.mean([e.implementation_shortfall_bps for e in self.episodes])) if self.episodes else 0.0
    @property
    def avg_p99_latency_us(self) -> float:
        return float(np.mean([e.p99_latency_us for e in self.episodes])) if self.episodes else 0.0
    @property
    def avg_goal_adherence(self) -> float:
        return float(np.mean([e.avg_goal_adherence for e in self.episodes])) if self.episodes else 0.0
    def to_dataframe(self) -> pd.DataFrame:
        """Convert per-episode metrics to a pandas DataFrame."""
        records = []
        for i, e in enumerate(self.episodes):
            records.append(
                {
                    "episode": i,
                    "total_pnl": e.total_pnl,
                    "sharpe_ratio": e.sharpe_ratio,
                    "max_drawdown": e.max_drawdown,
                    "impl_shortfall_bps": e.implementation_shortfall_bps,
                    "final_inventory": e.final_inventory,
                    "avg_goal_adherence": e.avg_goal_adherence,
                    "num_steps": e.num_steps,
                    "p99_latency_us": e.p99_latency_us,
                    "mean_latency_us": e.mean_latency_us,
                }
            )
        return pd.DataFrame(records)
    def summary(self) -> str:
        """Format a human-readable summary of backtesting results."""
        return (
            f"╔══════════════════════════════════════════╗\n"
            f"║        BACKTESTING RESULTS               ║\n"
            f"╠══════════════════════════════════════════╣\n"
            f"║  Episodes:              {self.n_episodes:>14d}  ║\n"
            f"║  Avg PnL:               {self.avg_pnl:>14.2f}  ║\n"
            f"║  Avg Sharpe Ratio:      {self.avg_sharpe:>14.4f}  ║\n"
            f"║  Avg Max Drawdown:      {self.avg_mdd:>14.4f}  ║\n"
            f"║  Avg IS (bps):          {self.avg_is_bps:>14.2f}  ║\n"
            f"║  Avg Goal Adherence:    {self.avg_goal_adherence:>14.4f}  ║\n"
            f"║  Avg p99 Latency (μs):  {self.avg_p99_latency_us:>14.1f}  ║\n"
            f"╚══════════════════════════════════════════╝"
        )
class Backtester:
    """Backtesting engine for the trained PPO agent.
    Runs the agent through multiple episodes in the Rust LOB environment,
    collecting detailed performance metrics.
    """
    def __init__(
        self,
        actor_critic: ActorCritic,
        lob_config: LOBConfig,
        ppo_config: PPOConfig,
        patchtst_config: PatchTSTConfig,
        device: torch.device,
        goal: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize the backtester.
        Args:
            actor_critic: Trained ActorCritic model.
            lob_config: LOB configuration.
            ppo_config: PPO configuration.
            patchtst_config: PatchTST configuration.
            device: Compute device.
            goal: Goal vector for evaluation. Uses zero vector if None.
        """
        self.actor_critic = actor_critic.to(device)
        self.actor_critic.eval()
        self.lob_config = lob_config
        self.ppo_config = ppo_config
        self.patchtst_config = patchtst_config
        self.device = device
        self.goal = goal if goal is not None else np.zeros(ppo_config.goal_dim, dtype=np.float32)
    def run_episode(self) -> EpisodeMetrics:
        """Run a single backtesting episode.
        Returns:
            Episode metrics.
        """
        env = LOBTradingEnv(
            config={
                "lob_config": self.lob_config,
                "ppo_config": self.ppo_config,
                "goal": self.goal.copy(),
            }
        )
        obs, info = env.reset()
        metrics = EpisodeMetrics()
        rewards: List[float] = []
        pnl_curve: List[float] = []
        cumulative_pnl = 0.0
        goal_adherences: List[float] = []
        done = False
        while not done:
            t0 = time.perf_counter()
            market_features = env.get_market_features()
            n_channels = min(self.patchtst_config.n_channels, market_features.shape[0])
            mf_input = market_features[:n_channels]
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
                mf_t = torch.tensor(mf_input, dtype=torch.float32).unsqueeze(0).to(self.device)
                goal_t = torch.tensor(self.goal, dtype=torch.float32).unsqueeze(0).to(self.device)
                action, _, _, _ = self.actor_critic.get_action_and_value(
                    obs_t, mf_t, goal_t
                )
                action_np = action.squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, info = env.step(action_np)
            t1 = time.perf_counter()
            metrics.step_latencies_us.append((t1 - t0) * 1e6)
            rewards.append(reward)
            cumulative_pnl += reward
            pnl_curve.append(cumulative_pnl)
            bv = info.get("behavior_vector", np.zeros(self.ppo_config.goal_dim))
            g_norm = np.linalg.norm(self.goal)
            h_norm = np.linalg.norm(bv)
            if g_norm > 1e-8 and h_norm > 1e-8:
                adherence = float(np.dot(self.goal, bv) / (g_norm * h_norm))
            else:
                adherence = 1.0
            goal_adherences.append(adherence)
            metrics.num_steps += 1
            done = terminated or truncated
        rewards_arr = np.array(rewards) if rewards else np.array([0.0])
        metrics.total_pnl = float(cumulative_pnl)
        metrics.sharpe_ratio = float(
            rewards_arr.mean() / (rewards_arr.std() + 1e-8)
        ) if len(rewards_arr) > 1 else 0.0
        metrics.final_inventory = float(info.get("inventory", 0))
        metrics.implementation_shortfall_bps = float(
            info.get("implementation_shortfall", 0)
        )
        metrics.avg_goal_adherence = float(np.mean(goal_adherences)) if goal_adherences else 0.0
        if pnl_curve:
            pnl_arr = np.array(pnl_curve)
            running_max = np.maximum.accumulate(pnl_arr)
            drawdowns = running_max - pnl_arr
            metrics.max_drawdown = float(np.max(drawdowns))
        return metrics
    def run(self, n_episodes: int = 100) -> BacktestResult:
        """Run multiple backtesting episodes.
        Args:
            n_episodes: Number of episodes to run.
        Returns:
            Aggregated backtest results.
        """
        result = BacktestResult()
        for i in range(n_episodes):
            episode_metrics = self.run_episode()
            result.episodes.append(episode_metrics)
            if (i + 1) % 10 == 0:
                logger.info(
                    "Backtest progress: %d/%d episodes | Avg PnL: %.2f",
                    i + 1,
                    n_episodes,
                    result.avg_pnl,
                )
        logger.info("\n%s", result.summary())
        return result
def run_backtest(
    checkpoint_path: Optional[str] = None,
    n_episodes: int = 100,
    goal: Optional[np.ndarray] = None,
) -> BacktestResult:
    """Convenience function to run a full backtest.
    Args:
        checkpoint_path: Path to trained model checkpoint.
        n_episodes: Number of episodes.
        goal: Goal vector for evaluation.
    Returns:
        Backtest results.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lob_cfg = LOBConfig()
    ppo_cfg = PPOConfig()
    tst_cfg = PatchTSTConfig()
    actor_critic = ActorCritic(
        obs_dim=lob_cfg.obs_dim,
        ppo_config=ppo_cfg,
        patchtst_config=tst_cfg,
    )
    if checkpoint_path and os.path.exists(checkpoint_path):
        import os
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
    return backtester.run(n_episodes)
