"""Self-supervised Masked Autoencoder pre-training for PatchTST.
Randomly masks 40% of input patches and trains a lightweight linear decoder
to reconstruct the masked patches using MSE loss. After pre-training, the
encoder weights are frozen for downstream use by the RL agent.
Usage:
    python -m python.representation.pretrain \
        --data_path data/market_features.npy \
        --epochs 100 \
        --batch_size 64
"""
from __future__ import annotations
import argparse
import logging
import os
import time
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from python.config import PatchTSTConfig
from python.representation.patch_tst import PatchTSTDecoder, PatchTSTEncoder
logger = logging.getLogger(__name__)
class TimeSeriesDataset(Dataset):
    """Dataset wrapper for multi-channel time-series data.
    Expects data of shape ``(N_samples, C, L)`` where C is the number of
    feature channels and L is the sequence length.
    """
    def __init__(self, data: np.ndarray) -> None:
        """Initialize the dataset.
        Args:
            data: Array of shape ``(N, C, L)``, dtype float32.
        """
        self.data = torch.from_numpy(data).float()
    def __len__(self) -> int:
        return self.data.shape[0]
    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]
class MaskedAutoencoderTrainer:
    """Trainer for PatchTST Masked Autoencoder pre-training.
    Randomly masks a fraction of input patches per sample, passes visible
    patches through the encoder, and trains a linear decoder to reconstruct
    the masked patches using MSE loss.
    """
    def __init__(
        self,
        config: PatchTSTConfig,
        device: torch.device,
        use_wandb: bool = True,
    ) -> None:
        self.config = config
        self.device = device
        self.use_wandb = use_wandb
        self.encoder = PatchTSTEncoder(
            seq_length=config.seq_length,
            patch_size=config.patch_size,
            stride=config.stride,
            n_channels=config.n_channels,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_layers,
            d_ff=config.d_ff,
            dropout=config.dropout,
        ).to(device)
        self.decoder = PatchTSTDecoder(
            d_model=config.d_model,
            patch_size=config.patch_size,
        ).to(device)
        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        self.optimizer = optim.AdamW(params, lr=config.pretrain_lr, weight_decay=1e-5)
        self.criterion = nn.MSELoss()
        self.n_patches = self.encoder.n_patches
        if self.use_wandb:
            try:
                import wandb
                self._wandb = wandb
            except ImportError:
                logger.warning("wandb not installed, disabling W&B logging.")
                self.use_wandb = False
    def _generate_mask(
        self, batch_size: int, n_channels: int
    ) -> torch.Tensor:
        """Generate random binary mask for patch masking.
        Args:
            batch_size: Number of samples in the batch.
            n_channels: Number of feature channels.
        Returns:
            Boolean mask of shape ``(B*C, N)`` where True = masked.
        """
        total = batch_size * n_channels
        n_mask = int(self.n_patches * self.config.mask_ratio)
        mask = torch.zeros(total, self.n_patches, dtype=torch.bool)
        for i in range(total):
            indices = torch.randperm(self.n_patches)[:n_mask]
            mask[i, indices] = True
        return mask.to(self.device)
    def _get_patch_targets(self, x: torch.Tensor) -> torch.Tensor:
        """Extract raw patch values as reconstruction targets.
        Args:
            x: Input of shape ``(B, C, L)``.
        Returns:
            Patches of shape ``(B, C, N, P)`` where P is patch_size.
        """
        patches = x.unfold(
            dimension=2, size=self.config.patch_size, step=self.config.stride
        )
        return patches
    def train_epoch(
        self, dataloader: DataLoader, epoch: int
    ) -> float:
        """Run one training epoch.
        Args:
            dataloader: DataLoader yielding batches of shape ``(B, C, L)``.
            epoch: Current epoch number.
        Returns:
            Average MSE loss for the epoch.
        """
        self.encoder.train()
        self.decoder.train()
        total_loss = 0.0
        n_batches = 0
        for batch in dataloader:
            batch = batch.to(self.device)
            batch_size = batch.shape[0]
            mask = self._generate_mask(batch_size, self.config.n_channels)
            _, patch_tokens = self.encoder(batch, mask=mask)
            tokens_flat = patch_tokens.reshape(
                batch_size * self.config.n_channels,
                self.n_patches,
                self.config.d_model,
            )
            reconstructed = self.decoder(tokens_flat)
            targets = self._get_patch_targets(batch)
            targets_flat = targets.reshape(
                batch_size * self.config.n_channels,
                self.n_patches,
                self.config.patch_size,
            )
            mask_expanded = mask.unsqueeze(-1).expand_as(reconstructed)
            masked_pred = reconstructed[mask_expanded]
            masked_target = targets_flat[mask_expanded]
            loss = self.criterion(masked_pred, masked_target)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.decoder.parameters()),
                max_norm=1.0,
            )
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)
        if self.use_wandb:
            self._wandb.log(
                {
                    "pretrain/epoch": epoch,
                    "pretrain/mse_loss": avg_loss,
                }
            )
        return avg_loss
    def train(
        self,
        dataset: Dataset,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        """Run the full pre-training loop.
        Args:
            dataset: A PyTorch Dataset yielding tensors of shape ``(C, L)``.
            epochs: Override for number of epochs (defaults to config).
            batch_size: Override for batch size (defaults to config).
        """
        epochs = epochs or self.config.pretrain_epochs
        batch_size = batch_size or self.config.pretrain_batch_size
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
        )
        logger.info(
            "Starting PatchTST MAE pre-training: %d epochs, %d samples",
            epochs,
            len(dataset),
        )
        best_loss = float("inf")
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            avg_loss = self.train_epoch(dataloader, epoch)
            elapsed = time.time() - t0
            logger.info(
                "Epoch %d/%d — Loss: %.6f — Time: %.1fs",
                epoch,
                epochs,
                avg_loss,
                elapsed,
            )
            if avg_loss < best_loss:
                best_loss = avg_loss
                self.save_encoder("best_encoder.pt")
        logger.info("Pre-training complete. Best loss: %.6f", best_loss)
    def save_encoder(self, path: str) -> None:
        """Save encoder weights to disk.
        Args:
            path: File path for the saved state dict.
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(self.encoder.state_dict(), path)
        logger.info("Encoder saved to %s", path)
    def save_full_model(self, path: str) -> None:
        """Save both encoder and decoder weights.
        Args:
            path: File path for the saved checkpoint.
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "decoder": self.decoder.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )
        logger.info("Full model saved to %s", path)
def freeze_encoder(encoder: PatchTSTEncoder) -> PatchTSTEncoder:
    """Freeze all encoder parameters for downstream usage.
    Args:
        encoder: A pre-trained PatchTSTEncoder instance.
    Returns:
        The same encoder with all parameters frozen (requires_grad=False).
    """
    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    logger.info("Encoder frozen: %d parameters", sum(p.numel() for p in encoder.parameters()))
    return encoder
def load_pretrained_encoder(
    config: PatchTSTConfig,
    checkpoint_path: str,
    device: torch.device,
    freeze: bool = True,
) -> PatchTSTEncoder:
    """Load a pre-trained encoder from a checkpoint file.
    Args:
        config: PatchTST configuration.
        checkpoint_path: Path to the saved state dict.
        device: Target device (CPU or CUDA).
        freeze: Whether to freeze parameters after loading.
    Returns:
        Loaded (and optionally frozen) PatchTSTEncoder.
    """
    encoder = PatchTSTEncoder(
        seq_length=config.seq_length,
        patch_size=config.patch_size,
        stride=config.stride,
        n_channels=config.n_channels,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        dropout=config.dropout,
    ).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    encoder.load_state_dict(state_dict)
    logger.info("Loaded encoder from %s", checkpoint_path)
    if freeze:
        encoder = freeze_encoder(encoder)
    return encoder
def generate_synthetic_data(
    n_samples: int = 10_000,
    n_channels: int = 6,
    seq_length: int = 512,
) -> np.ndarray:
    """Generate synthetic market-like time-series data for pre-training.
    Creates random-walk processes with varying drift and volatility to
    simulate realistic multi-channel financial data.
    Args:
        n_samples: Number of samples to generate.
        n_channels: Number of feature channels.
        seq_length: Length of each time-series.
    Returns:
        Array of shape ``(n_samples, n_channels, seq_length)``.
    """
    rng = np.random.default_rng(42)
    data = np.zeros((n_samples, n_channels, seq_length), dtype=np.float32)
    for i in range(n_samples):
        for c in range(n_channels):
            drift = rng.uniform(-0.0001, 0.0001)
            volatility = rng.uniform(0.001, 0.02)
            returns = rng.normal(drift, volatility, seq_length)
            price = 100.0 * np.exp(np.cumsum(returns))
            data[i, c] = (price - price.mean()) / (price.std() + 1e-8)
    return data
def main() -> None:
    """Entry point for pre-training."""
    parser = argparse.ArgumentParser(description="PatchTST MAE Pre-training")
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to .npy file of shape (N, C, L). Uses synthetic data if not provided.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--save_path", type=str, default="checkpoints/encoder.pt")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PatchTSTConfig(
        pretrain_epochs=args.epochs,
        pretrain_batch_size=args.batch_size,
    )
    if args.data_path and os.path.exists(args.data_path):
        data = np.load(args.data_path)
        logger.info("Loaded data from %s: shape %s", args.data_path, data.shape)
    else:
        logger.info("Generating synthetic pre-training data...")
        data = generate_synthetic_data(
            n_samples=10_000,
            n_channels=config.n_channels,
            seq_length=config.seq_length,
        )
    dataset = TimeSeriesDataset(data)
    if args.wandb:
        try:
            import wandb
            wandb.init(project="patchtst-pretrain", config=vars(config))
        except ImportError:
            logger.warning("wandb not installed.")
    trainer = MaskedAutoencoderTrainer(
        config=config, device=device, use_wandb=args.wandb
    )
    trainer.train(dataset)
    trainer.save_encoder(args.save_path)
if __name__ == "__main__":
    main()
