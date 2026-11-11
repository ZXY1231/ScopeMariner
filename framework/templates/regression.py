#!/usr/bin/env python3
"""
regression.py — Self-contained single-file image regression model template.

Part of the llm-autonomous-ml-framework. This template provides a complete
training pipeline for CNN-based image regression tasks. It generates synthetic
data when no real data path is provided, enabling smoke tests without data files.

Output format is compatible with collect_results.py for SLURM log parsing.

Usage:
    python regression.py --num_epochs 5 --batch_size 16 --learning_rate 1e-3
    python regression.py --train_data path/to/train.pt --val_data path/to/val.pt
"""

import argparse
import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -- Config --

@dataclass
class Config:
    """All hyperparameters and paths in one place."""
    # Data
    image_size: int = 64
    in_channels: int = 1
    num_outputs: int = 1
    train_data: Optional[str] = None
    val_data: Optional[str] = None
    h5_images_key: str = "images"
    h5_targets_key: str = "targets"
    synthetic_train_samples: int = 1024
    synthetic_val_samples: int = 256

    # Model
    base_channels: int = 32
    num_conv_blocks: int = 4
    fc_hidden: int = 128
    dropout: float = 0.1

    # Training
    batch_size: int = 16
    num_epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5

    # Output
    save_dir: str = "checkpoints"
    model_name: str = "regression_model"

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Config":
        """Override config fields from parsed CLI arguments."""
        cfg = cls()
        for k, v in vars(args).items():
            if v is not None and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


# -- Dataset --

def _synthetic_target_fn(image: torch.Tensor) -> float:
    """Compute a deterministic target from an image: mean intensity + spatial variance.

    This gives the model something learnable from the pixel distribution.
    """
    mean_val = image.mean().item()
    var_val = image.var().item()
    return mean_val + 0.5 * var_val


class SyntheticRegressionDataset(Dataset):
    """Generates random images with deterministic regression targets.

    Each image is sampled from a mixture of Gaussians placed at random
    positions, so the mean intensity and spatial variance vary meaningfully.
    The target is a known function of the image pixels.
    """

    def __init__(self, num_samples: int, image_size: int = 64,
                 in_channels: int = 1, seed: int = 42):
        self.num_samples = num_samples
        self.image_size = image_size
        self.in_channels = in_channels
        rng = torch.Generator().manual_seed(seed)

        # Pre-generate all images and targets for reproducibility
        self.images = []
        self.targets = []
        for _ in range(num_samples):
            img = self._generate_image(rng)
            target = _synthetic_target_fn(img)
            self.images.append(img)
            self.targets.append(target)

        self.targets_tensor = torch.tensor(self.targets, dtype=torch.float32)

    def _generate_image(self, rng: torch.Generator) -> torch.Tensor:
        """Create an image with 1-5 random Gaussian blobs on a noisy background."""
        img = torch.rand(self.in_channels, self.image_size, self.image_size,
                         generator=rng) * 0.1
        n_blobs = int(torch.randint(1, 6, (1,), generator=rng).item())
        ys = torch.arange(self.image_size, dtype=torch.float32)
        xs = torch.arange(self.image_size, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        for _ in range(n_blobs):
            cy = torch.rand(1, generator=rng).item() * self.image_size
            cx = torch.rand(1, generator=rng).item() * self.image_size
            sigma = 3.0 + torch.rand(1, generator=rng).item() * 8.0
            amplitude = 0.3 + torch.rand(1, generator=rng).item() * 0.7
            blob = amplitude * torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2)
                                         / (2 * sigma ** 2))
            for c in range(self.in_channels):
                img[c] += blob

        return img.clamp(0.0, 1.0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        return self.images[idx], self.targets_tensor[idx].unsqueeze(0)


class FileRegressionDataset(Dataset):
    """Loads pre-saved (images, targets) tensors from a .pt file.

    Expected file format: a dict with keys 'images' (N, C, H, W) and
    'targets' (N,) or (N, num_outputs).
    """

    def __init__(self, path: str):
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.images = data["images"].float()
        self.targets = data["targets"].float()
        if self.targets.ndim == 1:
            self.targets = self.targets.unsqueeze(1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.images[idx], self.targets[idx]


class HDF5RegressionDataset(Dataset):
    """Load regression data from HDF5 files.

    Reads images [N, C, H, W] and targets [N] or [N, D] using configurable keys.
    Uses lazy HDF5 reads. Compatible with num_workers=0 only.
    """

    def __init__(self, h5_path: str, images_key: str = "images",
                 targets_key: str = "targets"):
        super().__init__()
        import h5py
        self.h5_path = h5_path
        self.images_key = images_key
        self.targets_key = targets_key
        with h5py.File(h5_path, 'r') as f:
            self.size = f[images_key].shape[0]
            self.target_shape = f[targets_key].shape
        self._file = None

    def _open(self):
        if self._file is None:
            import h5py
            self._file = h5py.File(self.h5_path, 'r')

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        self._open()
        image = self._file[self.images_key][idx]
        target = self._file[self.targets_key][idx]
        image = torch.from_numpy(image.astype('float32'))
        target = torch.from_numpy(target.astype('float32') if hasattr(target, 'astype')
                                  else target)
        if target.ndim == 0:
            target = target.unsqueeze(0)
        return image, target

    def __del__(self):
        if self._file is not None:
            self._file.close()


def _resolve_data_path(cli_path: Optional[str], env_var: str, default: str) -> Optional[str]:
    """3-tier data path cascade: CLI arg > env var > default."""
    path = cli_path or os.environ.get(env_var) or default
    return path if path and os.path.isfile(path) else cli_path


def build_datasets(cfg: Config):
    """Build train and val datasets from HDF5, .pt files, or synthetic generation."""
    train_path = _resolve_data_path(cfg.train_data, 'TRAIN_H5_PATH', 'data/train.h5')
    val_path = _resolve_data_path(cfg.val_data, 'VAL_H5_PATH', 'data/val.h5')

    # HDF5 path — both files must exist
    if (train_path and train_path.endswith('.h5') and os.path.isfile(train_path)
            and val_path and val_path.endswith('.h5') and os.path.isfile(val_path)):
        print(f"Loading HDF5 data:")
        train_ds = HDF5RegressionDataset(
            train_path, images_key=cfg.h5_images_key,
            targets_key=cfg.h5_targets_key)
        val_ds = HDF5RegressionDataset(
            val_path, images_key=cfg.h5_images_key,
            targets_key=cfg.h5_targets_key)
        print(f"  Train: {train_path} ({len(train_ds)} samples)")
        print(f"  Val: {val_path} ({len(val_ds)} samples)")
        return train_ds, val_ds

    # .pt file path
    if cfg.train_data and os.path.isfile(cfg.train_data):
        train_ds = FileRegressionDataset(cfg.train_data)
    else:
        train_ds = SyntheticRegressionDataset(
            cfg.synthetic_train_samples, cfg.image_size, cfg.in_channels, seed=42)

    if cfg.val_data and os.path.isfile(cfg.val_data):
        val_ds = FileRegressionDataset(cfg.val_data)
    else:
        val_ds = SyntheticRegressionDataset(
            cfg.synthetic_val_samples, cfg.image_size, cfg.in_channels, seed=123)

    return train_ds, val_ds


# -- Model --

class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU -> Conv -> BatchNorm -> ReLU with residual."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(2)
        self.skip = (nn.Conv2d(in_ch, out_ch, 1, bias=False)
                     if in_ch != out_ch else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + identity)
        out = self.pool(out)
        return out


class CNNRegressor(nn.Module):
    """CNN encoder with global average pooling followed by FC regression head.

    Architecture:
        [ConvBlock x num_conv_blocks] -> GlobalAvgPool -> FC -> ReLU -> Dropout -> FC
    """

    def __init__(self, cfg: Config):
        super().__init__()
        channels = [cfg.in_channels]
        for i in range(cfg.num_conv_blocks):
            channels.append(cfg.base_channels * (2 ** i))

        blocks = []
        for i in range(cfg.num_conv_blocks):
            blocks.append(ConvBlock(channels[i], channels[i + 1]))
        self.encoder = nn.Sequential(*blocks)

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        enc_out_ch = channels[-1]
        self.head = nn.Sequential(
            nn.Linear(enc_out_ch, cfg.fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fc_hidden, cfg.num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: (B, C, H, W) -> (B, num_outputs)."""
        feat = self.encoder(x)
        feat = self.global_pool(feat).flatten(1)
        return self.head(feat)


# -- Loss --

class RegressionLoss(nn.Module):
    """MSE loss wrapper that also returns the raw MSE value for logging."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        mse_val = self.mse(pred, target)
        return mse_val, {"mse": mse_val.item()}


# -- Training --

def compute_metrics(all_preds: torch.Tensor, all_targets: torch.Tensor):
    """Compute RMSE and R2 score from collected predictions and targets."""
    diff = all_preds - all_targets
    mse = (diff ** 2).mean().item()
    rmse = math.sqrt(mse)

    ss_res = (diff ** 2).sum().item()
    ss_tot = ((all_targets - all_targets.mean()) ** 2).sum().item()
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {"rmse": rmse, "r2": r2, "mse": mse}


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer,
                    criterion: RegressionLoss, device: torch.device,
                    grad_clip: float):
    """Run one training epoch. Returns (avg_loss, avg_mse, grad_norm)."""
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_grad_norm = 0.0
    n_batches = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss, metrics = criterion(preds, targets)
        loss.backward()

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        total_mse += metrics["mse"]
        total_grad_norm += gn.item() if isinstance(gn, torch.Tensor) else gn
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    avg_mse = total_mse / max(n_batches, 1)
    avg_gn = total_grad_norm / max(n_batches, 1)
    return avg_loss, avg_mse, avg_gn


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, criterion: RegressionLoss,
             device: torch.device):
    """Run validation. Returns (avg_loss, avg_mse, metrics_dict)."""
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    n_batches = 0
    all_preds = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        preds = model(images)
        loss, metrics = criterion(preds, targets)

        total_loss += loss.item()
        total_mse += metrics["mse"]
        n_batches += 1
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    avg_loss = total_loss / max(n_batches, 1)
    avg_mse = total_mse / max(n_batches, 1)

    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    val_metrics = compute_metrics(all_preds, all_targets)

    return avg_loss, avg_mse, val_metrics


def train(cfg: Config):
    """Full training loop with logging, checkpointing, and LR scheduling."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}, Total Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    # Data
    train_ds, val_ds = build_datasets(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    # Model
    model = CNNRegressor(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=cfg.scheduler_patience,
        factor=cfg.scheduler_factor)
    criterion = RegressionLoss()

    # Checkpointing
    os.makedirs(cfg.save_dir, exist_ok=True)
    best_val_loss = float("inf")
    best_model_path = os.path.join(cfg.save_dir, f"{cfg.model_name}_best.pt")

    # Training loop
    for epoch in range(1, cfg.num_epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()

        train_loss, train_mse, grad_norm = train_one_epoch(
            model, train_loader, optimizer, criterion, device, cfg.grad_clip_norm)

        val_loss, val_mse, val_metrics = validate(
            model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        elapsed = time.time() - t0
        rmse = val_metrics["rmse"]
        r2 = val_metrics["r2"]

        # Print in the exact format collect_results.py expects
        print(f"Epoch {epoch}:")
        print(f"  Train Loss: {train_loss:.4f} (MSE: {train_mse:.4f})")
        print(f"  Val Loss: {val_loss:.4f} (MSE: {val_mse:.4f})")
        print(f"  [TASK] Precision: 0.0000, Recall: 0.0000, "
              f"F1: 0.0000, RMSE: {rmse:.4f}")
        print(f"  LR: {current_lr:.8f}, GradNorm: {grad_norm:.4f}")
        print(f"  R2: {r2:.4f} | Elapsed: {elapsed:.1f}s")
        if torch.cuda.is_available():
            print(f"  [GPU] Mem: {torch.cuda.max_memory_allocated()/1e9:.2f}GB, Reserved: {torch.cuda.memory_reserved()/1e9:.2f}GB")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_rmse": rmse,
                "val_r2": r2,
                "config": vars(cfg),
            }, best_model_path)
            print(f"  Saved best model: {best_model_path}, val_loss: {val_loss:.6f}")

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}")
    return model, best_model_path


@torch.no_grad()
def inference(model: nn.Module, images: torch.Tensor,
              device: torch.device) -> torch.Tensor:
    """Run inference on a batch of images. Returns predicted values."""
    model.eval()
    images = images.to(device)
    preds = model(images)
    return preds.cpu()


# -- Main --

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CNN Image Regression — single-file training template")

    # Required CLI args
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size (default: 16)")
    parser.add_argument("--num_epochs", type=int, default=None,
                        help="Number of training epochs (default: 20)")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Learning rate (default: 1e-3)")

    # Optional overrides
    parser.add_argument("--train_data", type=str, default=None,
                        help="Path to training data .pt file")
    parser.add_argument("--val_data", type=str, default=None,
                        help="Path to validation data .pt file")
    parser.add_argument("--image_size", type=int, default=None,
                        help="Image height and width (default: 64)")
    parser.add_argument("--in_channels", type=int, default=None,
                        help="Number of input channels (default: 1)")
    parser.add_argument("--num_outputs", type=int, default=None,
                        help="Number of regression outputs (default: 1)")
    parser.add_argument("--dropout", type=float, default=None,
                        help="Dropout rate (default: 0.1)")
    parser.add_argument("--weight_decay", type=float, default=None,
                        help="Weight decay (default: 1e-4)")
    parser.add_argument("--grad_clip_norm", type=float, default=None,
                        help="Gradient clipping max norm (default: 5.0)")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory to save checkpoints")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Model name for checkpoint files")
    parser.add_argument("--h5_images_key", type=str, default=None,
                        help="HDF5 dataset key for images (default: images)")
    parser.add_argument("--h5_targets_key", type=str, default=None,
                        help="HDF5 dataset key for targets (default: targets)")

    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.from_args(args)

    print("=" * 60)
    print("CNN Image Regression — Training")
    print("=" * 60)
    print(f"Config: batch_size={cfg.batch_size}, num_epochs={cfg.num_epochs}, "
          f"lr={cfg.learning_rate}, image_size={cfg.image_size}")
    print(f"Model: {cfg.num_conv_blocks} conv blocks, "
          f"base_channels={cfg.base_channels}, fc_hidden={cfg.fc_hidden}")
    print(f"Data: train={cfg.train_data or 'synthetic'}, "
          f"val={cfg.val_data or 'synthetic'}")
    print("=" * 60)

    model, best_path = train(cfg)
    print(f"Best model saved to: {best_path}")


if __name__ == "__main__":
    main()
