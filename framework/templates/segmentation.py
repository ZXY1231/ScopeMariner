#!/usr/bin/env python3
"""
segmentation.py — Self-contained U-Net segmentation model template.

Single-file template for the llm-autonomous-ml-framework. Contains:
Config, Dataset, U-Net Model, Dice+BCE Loss, Training loop, Inference, main().

Uses ONLY PyTorch. Generates synthetic data when no real data path is provided.

Usage:
    python segmentation.py --num_epochs 20 --batch_size 8 --learning_rate 1e-3
    python segmentation.py --num_epochs 1 --batch_size 4   # smoke test
"""

import argparse
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# -- Config --

@dataclass
class SegmentationConfig:
    """All hyperparameters and paths in one place."""
    # Data
    image_size: int = 128
    in_channels: int = 1
    num_classes: int = 2
    train_data_path: Optional[str] = None
    val_data_path: Optional[str] = None
    h5_images_key: str = "images"
    h5_masks_key: str = "masks"
    synthetic_train_samples: int = 200
    synthetic_val_samples: int = 50

    # Model
    encoder_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    bottleneck_channels: int = 1024
    dropout: float = 0.1

    # Training
    batch_size: int = 8
    num_epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    dice_weight: float = 1.0
    bce_weight: float = 1.0

    # Output
    save_dir: str = "checkpoints"
    model_name: str = "unet_segmentation"


# -- Dataset --

class SyntheticSegmentationDataset(Dataset):
    """Generates random images with circular/elliptical blob masks.

    Used for smoke tests when no real data path is provided.
    """

    def __init__(self, num_samples: int, image_size: int, num_classes: int,
                 in_channels: int = 1, seed: int = 42):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.rng = torch.Generator().manual_seed(seed)

        # Pre-generate all data so DataLoader workers are deterministic
        self.images = []
        self.masks = []
        for _ in range(num_samples):
            img, mask = self._generate_sample()
            self.images.append(img)
            self.masks.append(mask)

    def _generate_sample(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create a synthetic image with random blobs and a matching mask."""
        h, w = self.image_size, self.image_size
        # Background noise
        image = torch.randn(self.in_channels, h, w, generator=self.rng) * 0.1 + 0.3

        # Mask: long tensor with class indices [H, W]
        mask = torch.zeros(h, w, dtype=torch.long)

        # Add random circular blobs (class 1 .. num_classes-1)
        num_blobs = int(torch.randint(2, 8, (1,), generator=self.rng).item())
        yy = torch.arange(h).float().unsqueeze(1).expand(h, w)
        xx = torch.arange(w).float().unsqueeze(0).expand(h, w)

        for _ in range(num_blobs):
            cx = torch.randint(10, w - 10, (1,), generator=self.rng).item()
            cy = torch.randint(10, h - 10, (1,), generator=self.rng).item()
            radius = torch.randint(5, min(20, h // 4), (1,), generator=self.rng).item()
            cls_id = int(torch.randint(1, self.num_classes, (1,), generator=self.rng).item())

            dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
            blob_mask = dist_sq < radius ** 2
            mask[blob_mask] = cls_id

            # Make blobs brighter in the image
            intensity = 0.5 + 0.5 * torch.rand(1, generator=self.rng).item()
            for c in range(self.in_channels):
                image[c][blob_mask] = intensity + torch.randn(
                    blob_mask.sum(), generator=self.rng) * 0.05

        return image, mask

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.masks[idx]


class HDF5SegmentationDataset(Dataset):
    """Load segmentation data from HDF5 files.

    Reads images [N, C, H, W] and masks [N, H, W] using configurable keys.
    Uses lazy HDF5 reads. Compatible with num_workers=0 only.
    """

    def __init__(self, h5_path: str, images_key: str = "images",
                 masks_key: str = "masks"):
        super().__init__()
        import h5py
        self.h5_path = h5_path
        self.images_key = images_key
        self.masks_key = masks_key
        with h5py.File(h5_path, 'r') as f:
            self.size = f[images_key].shape[0]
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
        mask = self._file[self.masks_key][idx]
        image = torch.from_numpy(image.astype('float32'))
        mask = torch.from_numpy(mask.astype('int64'))
        return image, mask

    def __del__(self):
        if self._file is not None:
            self._file.close()


def build_dataloaders(cfg: SegmentationConfig) -> Tuple[DataLoader, DataLoader]:
    """Build train and val dataloaders. 3-tier cascade: CLI > env var > data/*.h5 > synthetic."""
    train_h5 = cfg.train_data_path or os.environ.get('TRAIN_H5_PATH') or 'data/train.h5'
    val_h5 = cfg.val_data_path or os.environ.get('VAL_H5_PATH') or 'data/val.h5'

    if os.path.isfile(train_h5) and os.path.isfile(val_h5):
        print(f"Loading HDF5 data:")
        train_ds = HDF5SegmentationDataset(
            train_h5, images_key=cfg.h5_images_key,
            masks_key=cfg.h5_masks_key)
        val_ds = HDF5SegmentationDataset(
            val_h5, images_key=cfg.h5_images_key,
            masks_key=cfg.h5_masks_key)
        print(f"  Train: {train_h5} ({len(train_ds)} samples)")
        print(f"  Val: {val_h5} ({len(val_ds)} samples)")
    else:
        train_ds = SyntheticSegmentationDataset(
            cfg.synthetic_train_samples, cfg.image_size,
            cfg.num_classes, cfg.in_channels, seed=42,
        )
        val_ds = SyntheticSegmentationDataset(
            cfg.synthetic_val_samples, cfg.image_size,
            cfg.num_classes, cfg.in_channels, seed=123,
        )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=0, drop_last=False,
    )
    return train_loader, val_loader


# -- Model --

class ConvBlock(nn.Module):
    """Two 3x3 convolutions each followed by BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Standard U-Net with configurable encoder depth and skip connections.

    Encoder: ConvBlock -> MaxPool  (repeated per level)
    Bottleneck: ConvBlock
    Decoder: Upsample -> Cat(skip) -> ConvBlock  (repeated per level)
    Output: 1x1 conv to num_classes
    """

    def __init__(self, cfg: SegmentationConfig):
        super().__init__()
        self.cfg = cfg
        enc_channels = cfg.encoder_channels  # e.g., [64, 128, 256, 512]

        # Encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_ch = cfg.in_channels
        for out_ch in enc_channels:
            self.encoders.append(ConvBlock(in_ch, out_ch, cfg.dropout))
            self.pools.append(nn.MaxPool2d(2))
            in_ch = out_ch

        # Bottleneck
        self.bottleneck = ConvBlock(enc_channels[-1], cfg.bottleneck_channels, cfg.dropout)

        # Decoder
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        in_ch = cfg.bottleneck_channels
        for out_ch in reversed(enc_channels):
            self.upconvs.append(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
            )
            # After concatenation with skip: out_ch (from upconv) + out_ch (skip) = 2*out_ch
            self.decoders.append(ConvBlock(out_ch * 2, out_ch, cfg.dropout))
            in_ch = out_ch

        # Output head
        self.head = nn.Conv2d(enc_channels[0], cfg.num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input: [B, C, H, W]. Output: [B, num_classes, H, W] logits."""
        # Encoder path - collect skip connections
        skips = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skips.append(x)
            x = pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder path - use skip connections in reverse
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            # Handle size mismatch from non-power-of-2 inputs
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear",
                                  align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        return self.head(x)


# -- Loss --

class DiceBCELoss(nn.Module):
    """Combined Dice loss and cross-entropy loss for segmentation.

    Dice loss provides good gradient signal for class-imbalanced masks.
    Cross-entropy provides stable per-pixel classification gradients.
    """

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0,
                 smooth: float = 1e-6):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def _dice_loss(self, pred_softmax: torch.Tensor,
                   target_onehot: torch.Tensor) -> torch.Tensor:
        """Compute mean Dice loss across classes.

        Args:
            pred_softmax: [B, C, H, W] softmax probabilities
            target_onehot: [B, C, H, W] one-hot encoded targets
        """
        dims = (0, 2, 3)  # Sum over batch, height, width
        intersection = (pred_softmax * target_onehot).sum(dim=dims)
        cardinality = pred_softmax.sum(dim=dims) + target_onehot.sum(dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute combined loss.

        Args:
            logits: [B, C, H, W] raw model output
            targets: [B, H, W] long tensor with class indices
        """
        ce_loss = self.ce(logits, targets)

        pred_softmax = F.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        target_onehot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()

        dice_loss = self._dice_loss(pred_softmax, target_onehot)

        return self.bce_weight * ce_loss + self.dice_weight * dice_loss


# -- Training --

def compute_metrics(logits: torch.Tensor, targets: torch.Tensor,
                    num_classes: int) -> dict:
    """Compute IoU, Dice, precision, recall per class and return mean values.

    Args:
        logits: [B, C, H, W] raw model output
        targets: [B, H, W] class index labels
    """
    preds = logits.argmax(dim=1)  # [B, H, W]
    metrics = {"iou_per_class": [], "dice_per_class": [],
               "precision_per_class": [], "recall_per_class": []}

    for cls in range(num_classes):
        pred_mask = (preds == cls)
        true_mask = (targets == cls)

        tp = (pred_mask & true_mask).sum().float()
        fp = (pred_mask & ~true_mask).sum().float()
        fn = (~pred_mask & true_mask).sum().float()

        # IoU
        union = tp + fp + fn
        iou = (tp / union).item() if union > 0 else 1.0
        metrics["iou_per_class"].append(iou)

        # Dice
        dice_denom = 2 * tp + fp + fn
        dice = (2 * tp / dice_denom).item() if dice_denom > 0 else 1.0
        metrics["dice_per_class"].append(dice)

        # Precision
        prec = (tp / (tp + fp)).item() if (tp + fp) > 0 else 1.0
        metrics["precision_per_class"].append(prec)

        # Recall
        rec = (tp / (tp + fn)).item() if (tp + fn) > 0 else 1.0
        metrics["recall_per_class"].append(rec)

    metrics["mean_iou"] = sum(metrics["iou_per_class"]) / num_classes
    metrics["mean_dice"] = sum(metrics["dice_per_class"]) / num_classes
    metrics["mean_precision"] = sum(metrics["precision_per_class"]) / num_classes
    metrics["mean_recall"] = sum(metrics["recall_per_class"]) / num_classes

    return metrics


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device,
                    cfg: SegmentationConfig) -> dict:
    """Train for one epoch. Returns dict with loss and metrics."""
    model.train()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_prec = 0.0
    total_rec = 0.0
    total_grad_norm = 0.0
    num_batches = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()

        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip_norm
        ).item()

        optimizer.step()

        with torch.no_grad():
            m = compute_metrics(logits, masks, cfg.num_classes)

        total_loss += loss.item()
        total_iou += m["mean_iou"]
        total_dice += m["mean_dice"]
        total_prec += m["mean_precision"]
        total_rec += m["mean_recall"]
        total_grad_norm += grad_norm
        num_batches += 1

    n = max(num_batches, 1)
    return {
        "loss": total_loss / n,
        "iou": total_iou / n,
        "dice": total_dice / n,
        "precision": total_prec / n,
        "recall": total_rec / n,
        "grad_norm": total_grad_norm / n,
    }


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device, cfg: SegmentationConfig) -> dict:
    """Validate model. Returns dict with loss and metrics."""
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_prec = 0.0
    total_rec = 0.0
    num_batches = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        m = compute_metrics(logits, masks, cfg.num_classes)

        total_loss += loss.item()
        total_iou += m["mean_iou"]
        total_dice += m["mean_dice"]
        total_prec += m["mean_precision"]
        total_rec += m["mean_recall"]
        num_batches += 1

    n = max(num_batches, 1)
    return {
        "loss": total_loss / n,
        "iou": total_iou / n,
        "dice": total_dice / n,
        "precision": total_prec / n,
        "recall": total_rec / n,
    }


def train(cfg: SegmentationConfig):
    """Full training loop with metric logging in collect_results.py format."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}, Total Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    # Data
    train_loader, val_loader = build_dataloaders(cfg)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Model
    model = UNet(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    # Loss and optimizer
    criterion = DiceBCELoss(dice_weight=cfg.dice_weight, bce_weight=cfg.bce_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.num_epochs, eta_min=cfg.learning_rate * 0.01
    )

    # Checkpoint directory
    os.makedirs(cfg.save_dir, exist_ok=True)
    best_val_loss = float("inf")
    best_model_path = os.path.join(cfg.save_dir, f"{cfg.model_name}_best.pt")

    for epoch in range(1, cfg.num_epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        train_stats = train_one_epoch(model, train_loader, criterion,
                                      optimizer, device, cfg)
        val_stats = validate(model, val_loader, criterion, device, cfg)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        # Map segmentation metrics to the [TASK] line format:
        #   Precision=precision, Recall=recall, F1=Dice, RMSE=1-IoU
        rmse_proxy = 1.0 - val_stats["iou"]

        # Print in EXACT format for collect_results.py parsing
        print(f"Epoch {epoch}:")
        print(f"  Train Loss: {train_stats['loss']:.4f} (MSE: 0.0000)")
        print(f"  Val Loss: {val_stats['loss']:.4f} (MSE: 0.0000)")
        print(f"  [TASK] Precision: {val_stats['precision']:.4f}, "
              f"Recall: {val_stats['recall']:.4f}, "
              f"F1: {val_stats['dice']:.4f}, "
              f"RMSE: {rmse_proxy:.4f}")
        print(f"  LR: {current_lr:.8f}, GradNorm: {train_stats['grad_norm']:.4f}")
        if torch.cuda.is_available():
            print(f"  [GPU] Mem: {torch.cuda.max_memory_allocated()/1e9:.2f}GB, Reserved: {torch.cuda.memory_reserved()/1e9:.2f}GB")

        # Save best model
        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "val_iou": val_stats["iou"],
                "val_dice": val_stats["dice"],
                "config": cfg,
            }, best_model_path)
            print(f"Saved best model: {best_model_path}, val_loss: {best_val_loss:.4f}")

        print(f"  Epoch time: {elapsed:.1f}s")

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")
    print(f"Best model saved to: {best_model_path}")
    return model


@torch.no_grad()
def inference(model: nn.Module, images: torch.Tensor,
              device: torch.device) -> torch.Tensor:
    """Run inference on a batch of images.

    Args:
        model: Trained UNet model
        images: [B, C, H, W] input tensor
        device: torch device

    Returns:
        predictions: [B, H, W] predicted class indices
    """
    model.eval()
    images = images.to(device)
    logits = model(images)
    return logits.argmax(dim=1)


# -- Main --

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="U-Net Segmentation — single-file template"
    )
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Training batch size (default: from config)")
    parser.add_argument("--num_epochs", type=int, default=None,
                        help="Number of training epochs (default: from config)")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Initial learning rate (default: from config)")
    parser.add_argument("--image_size", type=int, default=None,
                        help="Input image size (default: 128)")
    parser.add_argument("--num_classes", type=int, default=None,
                        help="Number of segmentation classes (default: 2)")
    parser.add_argument("--train_data", type=str, default=None,
                        help="Path to training data (default: synthetic)")
    parser.add_argument("--val_data", type=str, default=None,
                        help="Path to validation data (default: synthetic)")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Checkpoint save directory")
    parser.add_argument("--dropout", type=float, default=None,
                        help="Dropout rate (default: 0.1)")
    parser.add_argument("--grad_clip_norm", type=float, default=None,
                        help="Gradient clip norm (default: 5.0)")
    parser.add_argument("--h5_images_key", type=str, default=None,
                        help="HDF5 dataset key for images (default: images)")
    parser.add_argument("--h5_masks_key", type=str, default=None,
                        help="HDF5 dataset key for masks (default: masks)")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = SegmentationConfig()

    # Override config with CLI args
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_epochs is not None:
        cfg.num_epochs = args.num_epochs
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.image_size is not None:
        cfg.image_size = args.image_size
    if args.num_classes is not None:
        cfg.num_classes = args.num_classes
    if args.train_data is not None:
        cfg.train_data_path = args.train_data
    if args.val_data is not None:
        cfg.val_data_path = args.val_data
    if args.save_dir is not None:
        cfg.save_dir = args.save_dir
    if args.dropout is not None:
        cfg.dropout = args.dropout
    if args.grad_clip_norm is not None:
        cfg.grad_clip_norm = args.grad_clip_norm
    if args.h5_images_key is not None:
        cfg.h5_images_key = args.h5_images_key
    if args.h5_masks_key is not None:
        cfg.h5_masks_key = args.h5_masks_key

    print("=" * 60)
    print("U-Net Segmentation Template")
    print("=" * 60)
    print(f"  image_size:    {cfg.image_size}")
    print(f"  num_classes:   {cfg.num_classes}")
    print(f"  in_channels:   {cfg.in_channels}")
    print(f"  batch_size:    {cfg.batch_size}")
    print(f"  num_epochs:    {cfg.num_epochs}")
    print(f"  learning_rate: {cfg.learning_rate}")
    print(f"  dropout:       {cfg.dropout}")
    print(f"  encoder:       {cfg.encoder_channels}")
    print(f"  bottleneck:    {cfg.bottleneck_channels}")
    print(f"  dice_weight:   {cfg.dice_weight}")
    print(f"  bce_weight:    {cfg.bce_weight}")
    data_source = cfg.train_data_path if cfg.train_data_path else "synthetic"
    print(f"  data_source:   {data_source}")
    print("=" * 60)

    model = train(cfg)
    print("Done.")


if __name__ == "__main__":
    main()
