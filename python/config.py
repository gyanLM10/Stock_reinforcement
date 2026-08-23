"""Centralized configuration for the Hierarchical Neuro-Symbolic Trading Agent.
All hyperparameters are organized as frozen dataclasses for immutability and
clear documentation. Override values by constructing a new instance with
keyword arguments.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
@dataclass(frozen=True)
class LOBConfig:
    """Configuration for the Rust Limit Order Book simulation engine."""
    max_steps: int = 1_000
    """Maximum number of ticks per episode."""
    depth_levels: int = 5
    """Number of top-of-book price levels in observations."""
    initial_mid_price: int = 1_000_000
    """Starting mid-price in fixed-point (×10,000). E.g. 1_000_000 = $100.00."""
    tick_size: int = 1_000
    """Minimum price increment in fixed-point units. 1_000 = $0.10."""
    qty_per_level: int = 100
    """Quantity placed at each initial depth level during reset."""
    obs_dim: int = 20
    """Observation vector dimensionality produced by the engine."""
@dataclass(frozen=True)
class PatchTSTConfig:
    """Configuration for the PatchTST time-series encoder."""
    seq_length: int = 512
    """Input time-series sequence length L."""
    patch_size: int = 16
    """Size of each patch P."""
    stride: int = 8
    """Stride S between patches."""
    n_channels: int = 6
    """Number of input feature channels C (e.g., OHLCV + returns)."""
    d_model: int = 128
    """Transformer model dimension."""
    n_heads: int = 8
    """Number of attention heads in each Transformer layer."""
    n_layers: int = 4
    """Number of Transformer encoder layers."""
    d_ff: int = 512
    """Feed-forward inner dimension."""
    dropout: float = 0.1
    """Dropout rate applied throughout the Transformer."""
    mask_ratio: float = 0.4
    """Fraction of patches masked during self-supervised pretraining."""
    pretrain_lr: float = 1e-3
    """Learning rate for pretraining."""
    pretrain_epochs: int = 100
    """Number of pretraining epochs."""
    pretrain_batch_size: int = 64
    """Batch size for pretraining."""
@dataclass(frozen=True)
class PPOConfig:
    """Configuration for the Goal-Conditioned PPO agent."""
    goal_dim: int = 3
    """Dimensionality of the LLM goal vector g (volatility, direction, horizon)."""
    action_dim: int = 2
    """Action space dimensionality (price offset, size fraction)."""
    hidden_dim: int = 256
    """Hidden layer width in actor and critic MLPs."""
    gamma: float = 0.99
    """Discount factor."""
    gae_lambda: float = 0.95
    """GAE λ parameter for advantage estimation."""
    clip_epsilon: float = 0.2
    """PPO clipping parameter ε."""
    entropy_coeff: float = 0.01
    """Entropy bonus coefficient for exploration."""
    value_loss_coeff: float = 0.5
    """Value function loss coefficient."""
    max_grad_norm: float = 0.5
    """Gradient clipping norm."""
    lr: float = 3e-4
    """Adam learning rate."""
    inventory_penalty_lambda: float = 0.001
    """Penalty coefficient λ for inventory risk (q_t²)."""
    goal_alignment_beta: float = 0.01
    """Penalty coefficient β for goal misalignment (1 - cos(g, h_t))."""
    log_std_init: float = -0.5
    """Initial log standard deviation for the Gaussian policy."""
@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for the training pipeline."""
    total_timesteps: int = 1_000_000
    """Total environment steps across all episodes."""
    rollout_length: int = 2048
    """Number of steps per rollout before PPO update."""
    n_epochs: int = 10
    """Number of PPO optimization epochs per rollout."""
    batch_size: int = 64
    """Mini-batch size within each PPO epoch."""
    num_envs: int = 8
    """Number of parallel environment instances (Ray workers)."""
    seed: int = 42
    """Random seed for reproducibility."""
    log_interval: int = 10
    """Log metrics every N rollouts."""
    save_interval: int = 100
    """Save model checkpoint every N rollouts."""
    checkpoint_dir: str = "checkpoints"
    """Directory for model checkpoints."""
    wandb_project: str = "neuro-symbolic-trading-agent"
    """Weights & Biases project name."""
    wandb_entity: str | None = None
    """Weights & Biases entity (team or user)."""
@dataclass(frozen=True)
class SupervisorConfig:
    """Configuration for the LangGraph LLM Supervisor."""
    model_name: str = "gpt-4o"
    """LLM model to use for the supervisor."""
    temperature: float = 0.2
    """LLM sampling temperature."""
    max_retries: int = 3
    """Maximum number of retries for LLM calls."""
    execution_steps: int = 100
    """Number of RL execution steps per supervisor invocation."""
    mcp_server_host: str = "localhost"
    """MCP server hostname."""
    mcp_server_port: int = 8765
    """MCP server port."""
@dataclass(frozen=True)
class EvalConfig:
    """Configuration for evaluation and ablation studies."""
    eval_episodes: int = 100
    """Number of evaluation episodes per configuration."""
    ablation_configs: List[str] = field(
        default_factory=lambda: [
            "full_neuro_symbolic",
            "unconditioned_rl",
            "twap_baseline",
            "vwap_baseline",
        ]
    )
    """List of ablation configurations to benchmark."""
    num_eval_workers: int = 4
    """Number of parallel evaluation workers."""
def get_default_configs() -> dict[str, object]:
    """Return a dictionary of all default configuration objects."""
    return {
        "lob": LOBConfig(),
        "patch_tst": PatchTSTConfig(),
        "ppo": PPOConfig(),
        "training": TrainingConfig(),
        "supervisor": SupervisorConfig(),
        "eval": EvalConfig(),
    }
