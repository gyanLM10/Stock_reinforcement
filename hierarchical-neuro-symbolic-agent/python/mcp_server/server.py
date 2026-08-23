"""MCP Tool Server for the Hierarchical Neuro-Symbolic Trading Agent.
Exposes RL trading agent capabilities as MCP tools that the LangGraph
supervisor can invoke. Uses the official MCP Python SDK v2.x with the
``@mcp.tool()`` decorator pattern.
Tools:
    - ``execute_rl_trade``: Run the PPO agent with a given goal vector.
    - ``get_agent_status``: Query current agent state and performance.
Usage:
    python -m python.mcp_server.server
    Or with MCP Inspector:
    mcp dev python/mcp_server/server.py
"""
from __future__ import annotations
import logging
import os
import time
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, Field
logger = logging.getLogger(__name__)
class GoalPayload(BaseModel):
    """Payload sent from the LangGraph supervisor to the RL agent."""
    target_volatility: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="Execution aggressiveness."
    )
    inventory_direction: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="Desired position direction."
    )
    horizon: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="Execution urgency."
    )
    num_steps: int = Field(
        default=100, gt=0, description="Number of RL steps to execute."
    )
    checkpoint_path: Optional[str] = Field(
        default=None, description="Path to PPO checkpoint. Uses latest if None."
    )
class StepMetric(BaseModel):
    """Metrics for a single execution step."""
    step: int
    action: List[float]
    reward: float
    inventory: float
    mid_price: float
    pnl: float
class ExecutionResponse(BaseModel):
    """Response from the RL agent execution."""
    success: bool = True
    total_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    final_inventory: float = 0.0
    implementation_shortfall_bps: float = 0.0
    avg_goal_adherence: float = 0.0
    steps_executed: int = 0
    avg_reward: float = 0.0
    execution_time_ms: float = 0.0
    step_metrics: List[StepMetric] = Field(default_factory=list)
    error: Optional[str] = None
class AgentStatus(BaseModel):
    """Current status of the RL agent."""
    is_loaded: bool = False
    checkpoint_path: Optional[str] = None
    total_training_steps: int = 0
    current_inventory: float = 0.0
    current_pnl: float = 0.0
    device: str = "cpu"
class AgentManager:
    """Manages the lifecycle of the PPO trading agent.
    Handles model loading, goal conditioning, and step-by-step execution.
    """
    def __init__(self) -> None:
        self._actor_critic: Any = None
        self._env: Any = None
        self._device: str = "cpu"
        self._checkpoint_path: Optional[str] = None
        self._total_steps: int = 0
    def _ensure_loaded(self, checkpoint_path: Optional[str] = None) -> None:
        """Ensure the agent model and environment are loaded.
        Args:
            checkpoint_path: Optional path to a model checkpoint.
        """
        if self._actor_critic is not None and checkpoint_path == self._checkpoint_path:
            return
        import torch
        from python.agents.ppo import ActorCritic
        from python.config import LOBConfig, PPOConfig, PatchTSTConfig
        from python.environment.gym_wrapper import LOBTradingEnv
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(self._device)
        ppo_cfg = PPOConfig()
        tst_cfg = PatchTSTConfig()
        lob_cfg = LOBConfig()
        self._env = LOBTradingEnv(
            config={"lob_config": lob_cfg, "ppo_config": ppo_cfg}
        )
        self._actor_critic = ActorCritic(
            obs_dim=lob_cfg.obs_dim,
            ppo_config=ppo_cfg,
            patchtst_config=tst_cfg,
        ).to(device)
        if checkpoint_path and os.path.exists(checkpoint_path):
            state_dict = torch.load(
                checkpoint_path, map_location=device, weights_only=True
            )
            if "actor_critic" in state_dict:
                self._actor_critic.load_state_dict(state_dict["actor_critic"])
                self._total_steps = state_dict.get("total_steps", 0)
            else:
                self._actor_critic.load_state_dict(state_dict)
            self._checkpoint_path = checkpoint_path
            logger.info("Loaded checkpoint from %s", checkpoint_path)
        else:
            logger.info("No checkpoint loaded, using randomly initialized model.")
        self._actor_critic.eval()
    def execute(self, payload: GoalPayload) -> ExecutionResponse:
        """Execute the RL agent with the given goal for a specified number of steps.
        Args:
            payload: Goal payload from the supervisor.
        Returns:
            Execution response with detailed metrics.
        """
        import torch
        t0 = time.time()
        try:
            self._ensure_loaded(payload.checkpoint_path)
        except Exception as e:
            return ExecutionResponse(success=False, error=str(e))
        device = torch.device(self._device)
        goal = np.array(
            [payload.target_volatility, payload.inventory_direction, payload.horizon],
            dtype=np.float32,
        )
        self._env.set_goal(goal)
        obs, info = self._env.reset()
        step_metrics: List[StepMetric] = []
        total_reward = 0.0
        rewards: List[float] = []
        goal_adherences: List[float] = []
        for step_idx in range(payload.num_steps):
            market_features = self._env.get_market_features()
            n_channels = min(6, market_features.shape[0])
            mf_input = market_features[:n_channels]
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
                mf_t = torch.tensor(mf_input, dtype=torch.float32).unsqueeze(0).to(device)
                goal_t = torch.tensor(goal, dtype=torch.float32).unsqueeze(0).to(device)
                action, _, _, _ = self._actor_critic.get_action_and_value(
                    obs_t, mf_t, goal_t
                )
                action_np = action.squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, info = self._env.step(action_np)
            total_reward += reward
            rewards.append(reward)
            bv = info.get("behavior_vector", np.zeros(3))
            g_norm = np.linalg.norm(goal)
            h_norm = np.linalg.norm(bv)
            if g_norm > 1e-8 and h_norm > 1e-8:
                adherence = float(np.dot(goal, bv) / (g_norm * h_norm))
            else:
                adherence = 1.0
            goal_adherences.append(adherence)
            step_metrics.append(
                StepMetric(
                    step=step_idx,
                    action=action_np.tolist(),
                    reward=reward,
                    inventory=float(info.get("inventory", 0)),
                    mid_price=float(self._env._engine.mid_price()),
                    pnl=float(info.get("step_pnl", 0)),
                )
            )
            if terminated or truncated:
                break
        elapsed_ms = (time.time() - t0) * 1000
        rewards_arr = np.array(rewards) if rewards else np.array([0.0])
        sharpe = (
            float(rewards_arr.mean() / (rewards_arr.std() + 1e-8))
            if len(rewards_arr) > 1
            else 0.0
        )
        return ExecutionResponse(
            success=True,
            total_pnl=total_reward,
            sharpe_ratio=sharpe,
            final_inventory=float(info.get("inventory", 0)) if info else 0.0,
            implementation_shortfall_bps=float(
                info.get("implementation_shortfall", 0)
            ) if info else 0.0,
            avg_goal_adherence=float(np.mean(goal_adherences)) if goal_adherences else 0.0,
            steps_executed=len(step_metrics),
            avg_reward=float(np.mean(rewards)) if rewards else 0.0,
            execution_time_ms=elapsed_ms,
            step_metrics=step_metrics,
        )
    def get_status(self) -> AgentStatus:
        """Return the current agent status.
        Returns:
            Agent status object.
        """
        return AgentStatus(
            is_loaded=self._actor_critic is not None,
            checkpoint_path=self._checkpoint_path,
            total_training_steps=self._total_steps,
            current_inventory=float(
                self._env._engine.inventory() if self._env else 0
            ),
            current_pnl=0.0,
            device=self._device,
        )
_agent_manager = AgentManager()
def create_mcp_server() -> Any:
    """Create and configure the MCP server with tool registrations.
    Returns:
        Configured MCPServer instance.
    """
    from mcp.server import MCPServer
    mcp = MCPServer("NeuroSymbolicTradingAgent")
    @mcp.tool()
    def execute_rl_trade(
        target_volatility: float = 0.0,
        inventory_direction: float = 0.0,
        horizon: float = 0.0,
        num_steps: int = 100,
        checkpoint_path: str = "",
    ) -> dict:
        """Execute the RL trading agent with a goal vector.
        Runs the Goal-Conditioned PPO agent in the Rust LOB environment
        for the specified number of steps, conditioned on the provided
        goal parameters from the LLM supervisor.
        Args:
            target_volatility: Execution aggressiveness in [-1, 1].
            inventory_direction: Desired position in [-1, 1].
            horizon: Execution urgency in [-1, 1].
            num_steps: Number of RL steps to execute.
            checkpoint_path: Path to model checkpoint (empty = random init).
        Returns:
            Dictionary with execution metrics.
        """
        payload = GoalPayload(
            target_volatility=max(-1.0, min(1.0, target_volatility)),
            inventory_direction=max(-1.0, min(1.0, inventory_direction)),
            horizon=max(-1.0, min(1.0, horizon)),
            num_steps=num_steps,
            checkpoint_path=checkpoint_path if checkpoint_path else None,
        )
        result = _agent_manager.execute(payload)
        return result.model_dump()
    @mcp.tool()
    def get_agent_status() -> dict:
        """Get the current status of the RL trading agent.
        Returns the agent's load state, device, training progress,
        and current portfolio state.
        Returns:
            Dictionary with agent status information.
        """
        status = _agent_manager.get_status()
        return status.model_dump()
    return mcp
def main() -> None:
    """Entry point: start the MCP server."""
    logging.basicConfig(level=logging.INFO)
    logger.info("Starting Neuro-Symbolic Trading Agent MCP Server...")
    mcp = create_mcp_server()
    import asyncio
    from mcp.server.stdio import stdio_server
    async def run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await mcp.run(read_stream, write_stream)
    asyncio.run(run())
if __name__ == "__main__":
    main()
