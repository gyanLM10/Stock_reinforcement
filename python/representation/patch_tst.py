"""PatchTST: Patch Time Series Transformer Encoder.
Implements Channel-Independent PatchTST with learnable positional embeddings
for self-supervised representation learning of financial time-series data.
Architecture:
    Input (B, C, L) → Patching → Linear Projection → Positional Embedding
    → Transformer Encoder (×N layers) → Channel Aggregation → (B, d_model)
Reference:
    Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting with
    Transformers" (ICLR 2023).
"""
from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
class PatchEmbedding(nn.Module):
    """Convert time-series input into patch embeddings with positional encoding.
    Given input of shape ``(B, C, L)``, unfolds into patches of size ``P``
    with stride ``S``, producing ``N = floor((L - P) / S) + 1`` patches per
    channel.  Each patch is linearly projected into ``d_model`` dimensions
    and summed with learnable positional embeddings.
    """
    def __init__(
        self,
        seq_length: int,
        patch_size: int,
        stride: int,
        d_model: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.n_patches = (seq_length - patch_size) // stride + 1
        self.d_model = d_model
        self.projection = nn.Linear(patch_size, d_model)
        self.position_embedding = nn.Parameter(
            torch.randn(1, self.n_patches, d_model) * 0.02
        )
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        Args:
            x: Input tensor of shape ``(B, C, L)``.
        Returns:
            Patch embeddings of shape ``(B * C, N, d_model)`` where
            ``N`` is the number of patches.
        """
        batch_size, n_channels, seq_len = x.shape
        x = x.unfold(dimension=2, size=self.patch_size, step=self.stride)
        x = x.reshape(batch_size * n_channels, self.n_patches, self.patch_size)
        x = self.projection(x)
        x = x + self.position_embedding
        x = self.layer_norm(x)
        x = self.dropout(x)
        return x
class TransformerEncoderLayer(nn.Module):
    """Standard Transformer encoder layer with pre-norm architecture.
    Applies: LayerNorm → Multi-Head Self-Attention → Residual
             LayerNorm → Feed-Forward Network → Residual
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with pre-norm residual connections.
        Args:
            x: Input of shape ``(B, N, d_model)``.
            attn_mask: Optional attention mask.
            key_padding_mask: Optional padding mask of shape ``(B, N)``.
        Returns:
            Output of shape ``(B, N, d_model)``.
        """
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )
        x = self.dropout(x)
        x = residual + x
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x
        return x
class PatchTSTEncoder(nn.Module):
    """PatchTST encoder producing a fixed-size market embedding vector.
    Processes multi-channel time-series data through Channel-Independent
    patching, a stack of Transformer encoder layers, and channel aggregation
    to produce a single embedding vector per sample.
    Output shape: ``(B, d_model)``
    """
    def __init__(
        self,
        seq_length: int = 512,
        patch_size: int = 16,
        stride: int = 8,
        n_channels: int = 6,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_model = d_model
        self.patch_embedding = PatchEmbedding(
            seq_length=seq_length,
            patch_size=patch_size,
            stride=stride,
            d_model=d_model,
            dropout=dropout,
        )
        self.n_patches = self.patch_embedding.n_patches
        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.channel_projection = nn.Linear(n_channels, 1)
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        Args:
            x: Input of shape ``(B, C, L)`` where C is channels, L is length.
            mask: Optional boolean mask of shape ``(B*C, N)`` where True
                  indicates masked (excluded) patches.
        Returns:
            Tuple of:
              - embedding: Aggregated representation ``(B, d_model)``.
              - patch_tokens: All patch-level tokens ``(B, C, N, d_model)``
                (useful for pre-training decoder).
        """
        batch_size = x.shape[0]
        tokens = self.patch_embedding(x)
        key_padding_mask: Optional[torch.Tensor] = None
        if mask is not None:
            key_padding_mask = mask  
        for layer in self.encoder_layers:
            tokens = layer(tokens, key_padding_mask=key_padding_mask)
        tokens = self.final_norm(tokens)
        patch_tokens = tokens.reshape(
            batch_size, self.n_channels, self.n_patches, self.d_model
        )
        x_perm = patch_tokens.permute(0, 2, 3, 1)  
        x_agg = self.channel_projection(x_perm).squeeze(-1)  
        embedding = x_agg.mean(dim=1)
        return embedding, patch_tokens
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience method returning only the embedding vector.
        Args:
            x: Input of shape ``(B, C, L)``.
        Returns:
            Embedding of shape ``(B, d_model)``.
        """
        embedding, _ = self.forward(x)
        return embedding
class PatchTSTDecoder(nn.Module):
    """Lightweight linear decoder for Masked Autoencoder pre-training.
    Maps each patch token back to the original patch-size space for
    reconstruction.
    """
    def __init__(self, d_model: int, patch_size: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, patch_size),
        )
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Reconstruct patches from encoder tokens.
        Args:
            tokens: Patch tokens of shape ``(B*C, N, d_model)`` or
                    ``(B, C, N, d_model)``.
        Returns:
            Reconstructed patches of same leading dims with last dim = patch_size.
        """
        return self.head(tokens)
