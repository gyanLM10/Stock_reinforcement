"""Gymnasium wrapper for the Rust LOB simulation engine.
Provides a standard ``gymnasium.Env`` interface around the PyO3-bound
``RustLOBEngine``, enabling seamless integration with PPO training,
Ray RLlib distributed rollouts, and standard RL evaluation tools.
Action Space:
    Box([-1, -1], [1, 1], shape=(2,), dtype=float32)
      action[0]: Price offset from mid-price (normalized to [-1, 1]).
      action[1]: Order size fraction of remaining capacity ([-1, 1]).
Observation Space:
    Box(-inf, inf, shape=(obs_dim,), dtype=float32)
      20-dimensional vector from the Rust engine.
"""
from __future__ import annotations
import logging
from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from python.config import LOBConfig, PPOConfig
logger = logging.getLogger(__name__)
class LOBTradingEnv(gym.Env):
    """Gymnasium environment wrapping the Rust LOB simulation engine.
    This environment bridges the Gymnasium API with the high-performance
    Rust order book, translating continuous RL actions into discrete
    limit order operations.
    Attributes:
        metadata: Gymnasium metadata dict.
        observation_space: The observation space specification.
        action_space: The action space specification.
    """
    metadata: Dict[str, Any] = {"render_modes": ["human"]}
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the LOB trading environment.
        Args:
            config: Optional config dict. Supports keys:
                - ``lob_config``: LOBConfig instance.
                - ``ppo_config``: PPOConfig instance.
                - ``goal``: Initial goal vector (np.ndarray).
                - ``max_price_offset``: Max price offset in ticks (int).
                - ``max_order_qty``: Max order quantity per step (int).
        """
        super().__init__()
        config = config or {}
        self.lob_config: LOBConfig = config.get("lob_config", LOBConfig())
        self.ppo_config: PPOConfig = config.get("ppo_config", PPOConfig())
        self.goal: np.ndarray = config.get(
            "goal", np.zeros(self.ppo_config.goal_dim, dtype=np.float32)
        )
        self.max_price_offset: int = config.get("max_price_offset", 10)
        self.max_order_qty: int = config.get("max_order_qty", 50)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.lob_config.obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.ppo_config.action_dim,),
            dtype=np.float32,
        )
        self._feature_buffer: np.ndarray = np.zeros(
            (self.lob_config.obs_dim, 512), dtype=np.float32
        )
        self._buffer_idx: int = 0
        self._engine: Any = None  
        self._init_engine()
        self._step_count: int = 0
        self._episode_reward: float = 0.0
    def _init_engine(self) -> None:
        """Lazily import and initialize the Rust LOB engine."""
        try:
            import lob_engine  
            self._engine = lob_engine.RustLOBEngine(
                max_steps=self.lob_config.max_steps,
                depth_levels=self.lob_config.depth_levels,
            )
        except ImportError:
            logger.warning(
                "lob_engine Rust extension not found. Using fallback Python simulation. "
                "Build with `maturin develop --release` in crates/lob_engine/."
            )
            self._engine = _FallbackEngine(self.lob_config)
    def set_goal(self, goal: np.ndarray) -> None:
        """Update the goal vector (called by the LLM supervisor).
        Args:
            goal: New goal vector of shape ``(goal_dim,)`` in ``[-1, 1]``.
        """
        self.goal = np.clip(goal, -1.0, 1.0).astype(np.float32)
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment.
        Args:
            seed: Optional random seed.
            options: Optional reset options.
        Returns:
            Tuple of (observation, info_dict).
        """
        super().reset(seed=seed)
        obs_array = self._engine.reset(
            initial_mid_price=self.lob_config.initial_mid_price,
            tick_size=self.lob_config.tick_size,
            qty_per_level=self.lob_config.qty_per_level,
        )
        obs = np.array(obs_array, dtype=np.float32)
        self._feature_buffer = np.zeros(
            (self.lob_config.obs_dim, 512), dtype=np.float32
        )
        self._buffer_idx = 0
        self._update_feature_buffer(obs)
        self._step_count = 0
        self._episode_reward = 0.0
        info: Dict[str, Any] = {
            "goal": self.goal.copy(),
            "mid_price": self._engine.mid_price(),
        }
        return obs, info
    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one environment step.
        Translates the continuous action ``[-1, 1]^2`` into discrete
        limit order parameters and feeds them to the Rust engine.
        Args:
            action: Action array of shape ``(2,)`` in ``[-1, 1]``.
                action[0] = price offset direction/magnitude.
                action[1] = order size fraction.
        Returns:
            Tuple of (obs, reward, terminated, truncated, info).
        """
        action = np.clip(action, -1.0, 1.0)
        price_offset = int(round(action[0] * self.max_price_offset))
        size_frac = (action[1] + 1.0) / 2.0  
        qty = max(1, int(round(size_frac * self.max_order_qty)))
        side: int = 0 if price_offset >= 0 else 1  
        obs_array, step_pnl, done, info_obj = self._engine.step(
            side=side,
            price_offset=abs(price_offset),
            qty=qty,
        )
        obs = np.array(obs_array, dtype=np.float32)
        self._update_feature_buffer(obs)
        if isinstance(info_obj, dict):
            info = info_obj
        else:
            info = {}
        from python.agents.ppo import compute_behavior_vector, compute_reward
        inventory = float(info.get("inventory", 0))
        realized_pnl = float(info.get("realized_pnl", 0))
        time_remaining = obs[18] if len(obs) > 18 else 0.0
        behavior = compute_behavior_vector(
            inventory=inventory,
            realized_pnl=realized_pnl,
            time_remaining=float(time_remaining),
            goal_dim=self.ppo_config.goal_dim,
        )
        reward = compute_reward(
            step_pnl=float(step_pnl),
            inventory=inventory,
            goal=self.goal,
            behavior_vector=behavior,
            lambda_inv=self.ppo_config.inventory_penalty_lambda,
            beta_goal=self.ppo_config.goal_alignment_beta,
        )
        self._step_count += 1
        self._episode_reward += reward
        info["goal"] = self.goal.copy()
        info["behavior_vector"] = behavior
        info["episode_reward"] = self._episode_reward
        info["step_pnl"] = step_pnl
        terminated = bool(done)
        truncated = False
        return obs, reward, terminated, truncated, info
    def get_market_features(self) -> np.ndarray:
        """Return the current market feature buffer for PatchTST.
        Returns:
            Array of shape ``(n_channels, seq_length)`` where n_channels
            equals obs_dim (each observation dimension is a 'channel').
        """
        return self._feature_buffer.copy()
    def _update_feature_buffer(self, obs: np.ndarray) -> None:
        """Append observation to the rolling feature buffer.
        Args:
            obs: Current observation of shape ``(obs_dim,)``.
        """
        idx = self._buffer_idx % 512
        self._feature_buffer[:, idx] = obs
        self._buffer_idx += 1
    def render(self) -> None:
        """Render the environment state (human-readable print)."""
        print(
            f"Step: {self._step_count} | "
            f"Mid: {self._engine.mid_price()} | "
            f"Spread: {self._engine.spread()} | "
            f"Inventory: {self._engine.inventory()} | "
            f"Episode Reward: {self._episode_reward:.4f}"
        )
class _FallbackEngine:
    """Pure-Python fallback when Rust extension is not available.
    Provides the same interface as ``RustLOBEngine`` for development and
    testing without requiring a Rust toolchain.
    """
    def __init__(self, config: LOBConfig) -> None:
        self._config = config
        self._obs_dim = config.obs_dim
        self._step_count = 0
        self._max_steps = config.max_steps
        self._inventory: int = 0
        self._cash: int = 0
        self._mid: int = config.initial_mid_price
        self._arrival: int = config.initial_mid_price
    def reset(
        self,
        initial_mid_price: int = 1_000_000,
        tick_size: int = 1_000,
        qty_per_level: int = 100,
    ) -> np.ndarray:
        self._step_count = 0
        self._inventory = 0
        self._cash = 0
        self._mid = initial_mid_price
        self._arrival = initial_mid_price
        return self._obs()
    def step(
        self, side: int, price_offset: int, qty: int
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self._step_count += 1
        rng = np.random.default_rng()
        self._mid += int(rng.normal(0, 500))
        if rng.random() < 0.3 and qty > 0:
            fill_qty = min(qty, 10)
            if side == 0:  
                self._inventory += fill_qty
                self._cash -= self._mid * fill_qty // 10_000
            else:  
                self._inventory -= fill_qty
                self._cash += self._mid * fill_qty // 10_000
        step_pnl = 0.0  
        done = self._step_count >= self._max_steps
        info: Dict[str, Any] = {
            "inventory": self._inventory,
            "cash": self._cash,
            "step_count": self._step_count,
            "unrealized_pnl": 0,
            "realized_pnl": 0,
            "implementation_shortfall": 0,
        }
        return self._obs(), step_pnl, done, info
    def _obs(self) -> np.ndarray:
        obs = np.zeros(self._obs_dim, dtype=np.float32)
        arrival = max(self._arrival, 1)
        obs[0] = self._mid / arrival
        obs[1] = 1000.0 / arrival  
        obs[12] = self._inventory / 100.0
        obs[13] = self._cash / (arrival * 100.0)
        obs[18] = 1.0 - self._step_count / max(self._max_steps, 1)
        return obs
    def get_state(self) -> np.ndarray:
        return self._obs()
    def mid_price(self) -> int:
        return self._mid
    def spread(self) -> int:
        return 1000
    def inventory(self) -> int:
        return self._inventory
    def best_bid(self) -> int:
        return self._mid - 500
    def best_ask(self) -> int:
        return self._mid + 500
