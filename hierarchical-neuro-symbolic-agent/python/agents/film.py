"""Feature-wise Linear Modulation (FiLM) for goal-conditioned RL.
Implements the FiLM mechanism that modulates the PatchTST market embedding
``e_t`` with the LLM-generated goal vector ``g``:
    z_t = γ(g) ⊙ e_t + β(g)
where γ and β are learned affine transformations of the goal vector,
and ⊙ denotes element-wise (Hadamard) multiplication.
Reference:
    Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer"
    (AAAI 2018).
"""
from __future__ import annotations
import torch
import torch.nn as nn
class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation layer.
    Given a conditioning vector ``g ∈ [-1, 1]^k`` (the goal vector from the
    LLM supervisor), produces scale ``γ(g)`` and shift ``β(g)`` vectors that
    modulate an input embedding ``e_t``:
        z_t = γ(g) ⊙ e_t + β(g)
    Both γ and β are computed via learned two-layer MLPs with a GELU
    non-linearity, initialized so that γ ≈ 1 and β ≈ 0 at the start
    (identity-init) for stable initial training.
    """
    def __init__(
        self,
        goal_dim: int,
        feature_dim: int,
        hidden_dim: int = 128,
    ) -> None:
        """Initialize the FiLM layer.
        Args:
            goal_dim: Dimensionality of the goal/conditioning vector ``k``.
            feature_dim: Dimensionality of the feature embedding ``d_model``.
            hidden_dim: Width of the intermediate MLP layer.
        """
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(goal_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.gamma_head = nn.Linear(hidden_dim, feature_dim)
        nn.init.ones_(self.gamma_head.weight.data.mean(dim=1, keepdim=True).expand_as(self.gamma_head.weight))
        nn.init.zeros_(self.gamma_head.bias)
        nn.init.normal_(self.gamma_head.weight, mean=0.0, std=0.02)
        nn.init.ones_(self.gamma_head.bias)
        self.beta_head = nn.Linear(hidden_dim, feature_dim)
        nn.init.normal_(self.beta_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.beta_head.bias)
    def forward(
        self,
        embedding: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        """Apply FiLM modulation.
        Args:
            embedding: Market embedding ``e_t`` of shape ``(B, d_model)``.
            goal: Goal vector ``g`` of shape ``(B, k)`` with values in ``[-1, 1]``.
        Returns:
            Modulated representation ``z_t`` of shape ``(B, d_model)``.
        """
        h = self.trunk(goal)  
        gamma = self.gamma_head(h)  
        beta = self.beta_head(h)  
        z = gamma * embedding + beta
        return z
    def get_gamma_beta(
        self, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute and return γ and β separately (for logging/debugging).
        Args:
            goal: Goal vector of shape ``(B, k)``.
        Returns:
            Tuple of (gamma, beta), each of shape ``(B, d_model)``.
        """
        h = self.trunk(goal)
        gamma = self.gamma_head(h)
        beta = self.beta_head(h)
        return gamma, beta
class MultiFiLMLayer(nn.Module):
    """Stacked FiLM modulation with residual connections.
    Applies multiple rounds of FiLM conditioning for richer goal integration.
    Each layer has its own independent γ/β heads but all share the same
    goal input.
    """
    def __init__(
        self,
        goal_dim: int,
        feature_dim: int,
        hidden_dim: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        """Initialize stacked FiLM layers.
        Args:
            goal_dim: Dimensionality of the goal vector.
            feature_dim: Dimensionality of the feature embedding.
            hidden_dim: Width of FiLM MLPs.
            n_layers: Number of stacked FiLM layers.
            dropout: Dropout rate between layers.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            [FiLMLayer(goal_dim, feature_dim, hidden_dim) for _ in range(n_layers)]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(feature_dim) for _ in range(n_layers)]
        )
        self.dropout = nn.Dropout(dropout)
    def forward(
        self,
        embedding: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        """Apply stacked FiLM modulation with residual connections.
        Args:
            embedding: Market embedding of shape ``(B, d_model)``.
            goal: Goal vector of shape ``(B, k)``.
        Returns:
            Modulated representation of shape ``(B, d_model)``.
        """
        z = embedding
        for film, norm in zip(self.layers, self.norms):
            residual = z
            z = film(z, goal)
            z = norm(z)
            z = self.dropout(z)
            z = z + residual  
        return z
