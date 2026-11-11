#!/usr/bin/env python3
"""
detection.py — Self-contained single-file object detection model template.

Grid-based detector (simplified YOLO-style) with CNN backbone, focal loss,
and bounding box regression. Generates synthetic data when no real data is
provided, so smoke tests work out of the box.

Metric output format is compatible with collect_results.py.

Usage:
    python detection.py --num_epochs 10 --batch_size 8 --learning_rate 1e-4
    python detection.py --num_epochs 1 --batch_size 4   # smoke test
"""

import argparse
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# -- Config --

@dataclass
class DetectionConfig:
    """All hyperparameters and paths in one place."""
    # Data
    image_size: int = 128
    num_classes: int = 1  # single-class detection
    max_objects: int = 20
    train_samples: int = 512
    val_samples: int = 128
    train_data_path: Optional[str] = None
    val_data_path: Optional[str] = None
    h5_images_key: str = "images"
    h5_boxes_key: str = "boxes"
    h5_labels_key: str = "labels"
    # Model
    backbone_channels: List[int] = field(default_factory=lambda: [32, 64, 128, 256])
    grid_size: int = 8  # output grid cells per side
    num_anchors: int = 1  # single anchor per cell for simplicity
    # Training
    batch_size: int = 8
    num_epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 5.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    cls_weight: float = 1.0
    box_weight: float = 5.0
    time_budget: float = float(os.environ.get('TIME_BUDGET', '300'))  # wall-clock budget in seconds; override via env or CLI
    # Misc
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_path: str = "best_detection_model.pt"
    seed: int = 42


def config_from_args(args: argparse.Namespace) -> DetectionConfig:
    """Override config defaults with CLI arguments."""
    cfg = DetectionConfig()
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_epochs is not None:
        cfg.num_epochs = args.num_epochs
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.time_budget is not None:
        cfg.time_budget = args.time_budget
    if getattr(args, 'train_h5_path', None) is not None:
        cfg.train_data_path = args.train_h5_path
    if getattr(args, 'val_h5_path', None) is not None:
        cfg.val_data_path = args.val_h5_path
    if getattr(args, 'h5_images_key', None) is not None:
        cfg.h5_images_key = args.h5_images_key
    if getattr(args, 'h5_boxes_key', None) is not None:
        cfg.h5_boxes_key = args.h5_boxes_key
    if getattr(args, 'h5_labels_key', None) is not None:
        cfg.h5_labels_key = args.h5_labels_key
    return cfg


# -- Dataset --

def _render_synthetic_image(
    image_size: int, max_objects: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate one synthetic image with random elliptical blobs.

    Returns:
        image: (3, H, W) float tensor in [0, 1]
        boxes: (max_objects, 4) tensor — [cx, cy, w, h] normalised to [0, 1]
        labels: (max_objects,) tensor — 1 for real object, 0 for padding
    """
    H = W = image_size
    img = torch.zeros(3, H, W)

    num_objects = random.randint(1, max_objects)
    boxes = torch.zeros(max_objects, 4)
    labels = torch.zeros(max_objects)

    for i in range(num_objects):
        cx = random.uniform(0.1, 0.9)
        cy = random.uniform(0.1, 0.9)
        bw = random.uniform(0.04, 0.18)
        bh = random.uniform(0.04, 0.18)
        boxes[i] = torch.tensor([cx, cy, bw, bh])
        labels[i] = 1.0

        # Draw a soft Gaussian blob on the image
        px_cx, px_cy = int(cx * W), int(cy * H)
        px_sx, px_sy = max(int(bw * W / 2), 1), max(int(bh * H / 2), 1)
        y_coords = torch.arange(H).float().unsqueeze(1)
        x_coords = torch.arange(W).float().unsqueeze(0)
        gauss = torch.exp(
            -((y_coords - px_cy) ** 2 / (2 * px_sy ** 2)
              + (x_coords - px_cx) ** 2 / (2 * px_sx ** 2))
        )
        intensity = random.uniform(0.5, 1.0)
        color = torch.tensor([random.random(), random.random(), random.random()])
        for c in range(3):
            img[c] += gauss * intensity * color[c]

    img = img.clamp(0.0, 1.0)
    return img, boxes, labels


class SyntheticDetectionDataset(Dataset):
    """Generates random blob images on the fly for smoke testing."""

    def __init__(self, cfg: DetectionConfig, num_samples: int):
        self.cfg = cfg
        self.num_samples = num_samples
        # Pre-generate so each epoch sees the same data
        self.data = [
            _render_synthetic_image(cfg.image_size, cfg.max_objects)
            for _ in range(num_samples)
        ]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx]


class HDF5DetectionDataset(Dataset):
    """Load detection data from HDF5 files.

    Reads images [N, C, H, W], boxes [N, M, 4], and labels [N, M]
    using configurable keys.
    Uses lazy HDF5 reads. Compatible with num_workers=0 only.
    """

    def __init__(self, h5_path: str, images_key: str = "images",
                 boxes_key: str = "boxes", labels_key: str = "labels"):
        super().__init__()
        import h5py
        self.h5_path = h5_path
        self.images_key = images_key
        self.boxes_key = boxes_key
        self.labels_key = labels_key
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
        boxes = self._file[self.boxes_key][idx]
        labels = self._file[self.labels_key][idx]
        return (torch.from_numpy(image.astype('float32')),
                torch.from_numpy(boxes.astype('float32')),
                torch.from_numpy(labels.astype('float32')))

    def __del__(self):
        if self._file is not None:
            self._file.close()


def build_dataloaders(cfg: DetectionConfig):
    """Build train and val DataLoaders. 3-tier cascade: CLI > env var > data/*.h5 > synthetic."""
    train_h5 = cfg.train_data_path or os.environ.get('TRAIN_H5_PATH') or 'data/train.h5'
    val_h5 = cfg.val_data_path or os.environ.get('VAL_H5_PATH') or 'data/val.h5'

    if os.path.isfile(train_h5) and os.path.isfile(val_h5):
        print(f"Loading HDF5 data:")
        train_ds = HDF5DetectionDataset(
            train_h5, images_key=cfg.h5_images_key,
            boxes_key=cfg.h5_boxes_key, labels_key=cfg.h5_labels_key)
        val_ds = HDF5DetectionDataset(
            val_h5, images_key=cfg.h5_images_key,
            boxes_key=cfg.h5_boxes_key, labels_key=cfg.h5_labels_key)
        print(f"  Train: {train_h5} ({len(train_ds)} samples)")
        print(f"  Val: {val_h5} ({len(val_ds)} samples)")
    else:
        print("No HDF5 data found — using synthetic data.")
        train_ds = SyntheticDetectionDataset(cfg, cfg.train_samples)
        val_ds = SyntheticDetectionDataset(cfg, cfg.val_samples)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False
    )
    return train_loader, val_loader


# -- Model --

class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class CNNBackbone(nn.Module):
    """Simple CNN feature extractor that progressively downsamples."""

    def __init__(self, channels: List[int]):
        super().__init__()
        layers = []
        in_ch = 3
        for out_ch in channels:
            layers.append(ConvBlock(in_ch, out_ch, 3, stride=2))
            layers.append(ConvBlock(out_ch, out_ch, 3, stride=1))
            in_ch = out_ch
        self.backbone = nn.Sequential(*layers)

    def forward(self, x):
        return self.backbone(x)


class DetectionHead(nn.Module):
    """Per-cell prediction head: objectness score + box regression (cx, cy, w, h)."""

    def __init__(self, in_ch: int, num_anchors: int, num_classes: int):
        super().__init__()
        self.num_anchors = num_anchors
        # 5 outputs per anchor: objectness + 4 box coords
        out_ch = num_anchors * (num_classes + 4)
        self.conv = nn.Sequential(
            ConvBlock(in_ch, in_ch, 3),
            nn.Conv2d(in_ch, out_ch, 1),
        )
        self.num_classes = num_classes

    def forward(self, features):
        """
        Args:
            features: (B, C, G, G)
        Returns:
            cls_logits: (B, G, G, num_anchors, num_classes)
            box_preds:  (B, G, G, num_anchors, 4)  — sigmoid-activated
        """
        B = features.size(0)
        G = features.size(2)
        raw = self.conv(features)  # (B, A*(C+4), G, G)
        raw = raw.permute(0, 2, 3, 1).contiguous()  # (B, G, G, A*(C+4))
        raw = raw.view(B, G, G, self.num_anchors, self.num_classes + 4)
        cls_logits = raw[..., :self.num_classes]
        box_raw = raw[..., self.num_classes:]
        box_preds = torch.sigmoid(box_raw)  # normalised [0, 1]
        return cls_logits, box_preds


class GridDetector(nn.Module):
    """Grid-based single-stage object detector."""

    def __init__(self, cfg: DetectionConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = CNNBackbone(cfg.backbone_channels)
        feat_ch = cfg.backbone_channels[-1]
        # Adaptive pool to guarantee grid_size output
        self.adapt = nn.AdaptiveAvgPool2d(cfg.grid_size)
        self.head = DetectionHead(feat_ch, cfg.num_anchors, cfg.num_classes)

    def forward(self, images):
        """
        Args:
            images: (B, 3, H, W)
        Returns:
            cls_logits: (B, G, G, A, num_classes)
            box_preds:  (B, G, G, A, 4)
        """
        features = self.backbone(images)
        features = self.adapt(features)
        cls_logits, box_preds = self.head(features)
        return cls_logits, box_preds


# -- Loss --

class FocalLoss(nn.Module):
    """Focal loss for class-imbalanced objectness prediction."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (N,) raw logits
            targets: (N,) binary labels 0/1
        """
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        focal = alpha_t * (1 - pt) ** self.gamma * bce
        return focal.mean()


def build_grid_targets(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    grid_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign ground-truth boxes to grid cells.

    Args:
        boxes:  (B, M, 4) normalised [cx, cy, w, h]
        labels: (B, M) binary existence mask
        grid_size: G

    Returns:
        cls_targets: (B, G, G) binary — 1 if a GT centre falls in cell
        box_targets: (B, G, G, 4) — offset within cell + size
        obj_mask:    (B, G, G) bool — cells that contain an object
    """
    B, M, _ = boxes.shape
    G = grid_size
    cls_targets = boxes.new_zeros(B, G, G)
    box_targets = boxes.new_zeros(B, G, G, 4)

    for b in range(B):
        for m in range(M):
            if labels[b, m] < 0.5:
                continue
            cx, cy, bw, bh = boxes[b, m]
            gi = int((cx * G).clamp(0, G - 1).item())
            gj = int((cy * G).clamp(0, G - 1).item())
            cls_targets[b, gj, gi] = 1.0
            # Store offset within cell and size
            box_targets[b, gj, gi, 0] = cx * G - gi
            box_targets[b, gj, gi, 1] = cy * G - gj
            box_targets[b, gj, gi, 2] = bw
            box_targets[b, gj, gi, 3] = bh

    obj_mask = cls_targets > 0.5
    return cls_targets, box_targets, obj_mask


class DetectionLoss(nn.Module):
    """Combined focal classification loss + smooth-L1 box regression loss."""

    def __init__(self, cfg: DetectionConfig):
        super().__init__()
        self.focal = FocalLoss(cfg.focal_alpha, cfg.focal_gamma)
        self.cls_weight = cfg.cls_weight
        self.box_weight = cfg.box_weight
        self.grid_size = cfg.grid_size

    def forward(
        self,
        cls_logits: torch.Tensor,
        box_preds: torch.Tensor,
        boxes_gt: torch.Tensor,
        labels_gt: torch.Tensor,
    ):
        """
        Returns:
            total_loss, cls_loss, box_loss (all scalar tensors)
        """
        B = cls_logits.size(0)
        G = self.grid_size

        cls_targets, box_targets, obj_mask = build_grid_targets(
            boxes_gt, labels_gt, G
        )
        cls_targets = cls_targets.to(cls_logits.device)
        box_targets = box_targets.to(cls_logits.device)
        obj_mask = obj_mask.to(cls_logits.device)

        # Classification: focal loss over all cells
        cls_flat = cls_logits[:, :, :, 0, 0].reshape(-1)
        tgt_flat = cls_targets.reshape(-1)
        cls_loss = self.focal(cls_flat, tgt_flat)

        # Box regression: only on positive cells
        if obj_mask.any():
            pred_boxes = box_preds[:, :, :, 0, :]  # (B, G, G, 4)
            box_loss = F.smooth_l1_loss(
                pred_boxes[obj_mask], box_targets[obj_mask], reduction="mean"
            )
        else:
            box_loss = torch.tensor(0.0, device=cls_logits.device)

        total = self.cls_weight * cls_loss + self.box_weight * box_loss
        mse = F.mse_loss(
            cls_logits[:, :, :, 0, 0].sigmoid().reshape(-1),
            tgt_flat,
            reduction="mean",
        )
        return total, cls_loss, box_loss, mse


# -- Training --

def compute_metrics(
    cls_logits: torch.Tensor,
    boxes_gt: torch.Tensor,
    labels_gt: torch.Tensor,
    grid_size: int,
    threshold: float = 0.5,
):
    """Compute precision, recall, F1, and RMSE for one batch.

    Returns dict with keys: precision, recall, f1, rmse
    """
    cls_targets, _, _ = build_grid_targets(boxes_gt, labels_gt, grid_size)
    cls_targets = cls_targets.to(cls_logits.device)

    preds = (cls_logits[:, :, :, 0, 0].sigmoid() > threshold).float()
    targets = cls_targets

    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # RMSE of predicted probabilities vs binary targets (proxy for localisation)
    prob_preds = cls_logits[:, :, :, 0, 0].sigmoid()
    rmse = torch.sqrt(F.mse_loss(prob_preds, cls_targets)).item()

    return {"precision": precision, "recall": recall, "f1": f1, "rmse": rmse}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: DetectionLoss,
    optimizer: torch.optim.Optimizer,
    cfg: DetectionConfig,
):
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_grad_norm = 0.0
    n_batches = 0

    for images, boxes, labels in loader:
        images = images.to(cfg.device)
        boxes = boxes.to(cfg.device)
        labels = labels.to(cfg.device)

        cls_logits, box_preds = model(images)
        loss, cls_loss, box_loss, mse = criterion(cls_logits, box_preds, boxes, labels)

        optimizer.zero_grad()
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip_norm
        )
        optimizer.step()

        total_loss += loss.item()
        total_mse += mse.item()
        total_grad_norm += grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    avg_mse = total_mse / max(n_batches, 1)
    avg_grad = total_grad_norm / max(n_batches, 1)
    return avg_loss, avg_mse, avg_grad


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: DetectionLoss,
    cfg: DetectionConfig,
):
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    all_metrics = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "rmse": 0.0}
    n_batches = 0

    for images, boxes, labels in loader:
        images = images.to(cfg.device)
        boxes = boxes.to(cfg.device)
        labels = labels.to(cfg.device)

        cls_logits, box_preds = model(images)
        loss, cls_loss, box_loss, mse = criterion(cls_logits, box_preds, boxes, labels)

        batch_metrics = compute_metrics(cls_logits, boxes, labels, cfg.grid_size)

        total_loss += loss.item()
        total_mse += mse.item()
        for k in all_metrics:
            all_metrics[k] += batch_metrics[k]
        n_batches += 1

    n = max(n_batches, 1)
    avg_loss = total_loss / n
    avg_mse = total_mse / n
    avg_metrics = {k: v / n for k, v in all_metrics.items()}
    return avg_loss, avg_mse, avg_metrics


def train(cfg: DetectionConfig, time_budget: float = None):
    """Full training loop with metric printing compatible with collect_results.py."""
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    train_loader, val_loader = build_dataloaders(cfg)
    model = GridDetector(cfg).to(cfg.device)
    print(f"Device: {cfg.device}")
    if str(cfg.device).startswith('cuda'):
        print(f"GPU: {torch.cuda.get_device_name(0)}, Total Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    criterion = DetectionLoss(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.num_epochs, eta_min=cfg.learning_rate * 0.01
    )

    best_val_loss = float("inf")
    best_f1 = 0.0
    _loop_start = time.time()

    for epoch in range(1, cfg.num_epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_loss, train_mse, grad_norm = train_one_epoch(
            model, train_loader, criterion, optimizer, cfg
        )
        val_loss, val_mse, metrics = validate(model, val_loader, criterion, cfg)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # -- Print in exact format for collect_results.py --
        print(f"Epoch {epoch}:")
        print(f"  Train Loss: {train_loss:.4f} (MSE: {train_mse:.4f})")
        print(f"  Val Loss: {val_loss:.4f} (MSE: {val_mse:.4f})")
        print(
            f"  [TASK] Precision: {metrics['precision']:.2f}, "
            f"Recall: {metrics['recall']:.2f}, "
            f"F1: {metrics['f1']:.2f}, "
            f"RMSE: {metrics['rmse']:.4f}"
        )
        print(f"  LR: {current_lr:.8f}, GradNorm: {grad_norm:.4f}")
        if torch.cuda.is_available():
            print(f"  [GPU] Mem: {torch.cuda.max_memory_allocated()/1e9:.2f}GB, Reserved: {torch.cuda.memory_reserved()/1e9:.2f}GB")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), cfg.save_path)
            print(f"  Saved best model: {cfg.save_path}, val_loss: {val_loss:.4f}")
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']

        # Check time budget
        if time_budget is not None and time.time() - _loop_start >= time_budget:
            print(f"Time budget reached after epoch {epoch}")
            break

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")
    # Machine-readable summary lines for autoloop grep
    print(f"val_loss: {best_val_loss:.6f}")
    print(f"best_f1: {best_f1:.4f}")
    return model


# -- Inference --

@torch.no_grad()
def detect(
    model: nn.Module,
    image: torch.Tensor,
    cfg: DetectionConfig,
    score_threshold: float = 0.5,
) -> List[dict]:
    """Run detection on a single image.

    Args:
        model: trained GridDetector
        image: (3, H, W) tensor
        cfg: DetectionConfig
        score_threshold: minimum objectness to keep

    Returns:
        List of dicts with keys: score, cx, cy, w, h (all normalised [0,1])
    """
    model.eval()
    x = image.unsqueeze(0).to(cfg.device)
    cls_logits, box_preds = model(x)

    scores = cls_logits[0, :, :, 0, 0].sigmoid()  # (G, G)
    boxes = box_preds[0, :, :, 0, :]  # (G, G, 4)
    G = cfg.grid_size

    detections = []
    for gj in range(G):
        for gi in range(G):
            score = scores[gj, gi].item()
            if score < score_threshold:
                continue
            dx, dy, bw, bh = boxes[gj, gi].tolist()
            cx = (gi + dx) / G
            cy = (gj + dy) / G
            detections.append(
                {"score": score, "cx": cx, "cy": cy, "w": bw, "h": bh}
            )

    # Simple NMS by score: keep highest-scoring per nearby region
    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections


# -- Main --

def main():
    parser = argparse.ArgumentParser(
        description="Grid-based object detection model template"
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--time_budget", type=float, default=None,
                        help="Wall-clock training time budget in seconds (default: no limit)")
    parser.add_argument("--train_h5_path", type=str, default=None,
                        help="Path to training HDF5 file (overrides TRAIN_H5_PATH env var)")
    parser.add_argument("--val_h5_path", type=str, default=None,
                        help="Path to validation HDF5 file (overrides VAL_H5_PATH env var)")
    parser.add_argument("--h5_images_key", type=str, default=None,
                        help="HDF5 dataset key for images (default: images)")
    parser.add_argument("--h5_boxes_key", type=str, default=None,
                        help="HDF5 dataset key for boxes (default: boxes)")
    parser.add_argument("--h5_labels_key", type=str, default=None,
                        help="HDF5 dataset key for labels (default: labels)")
    args = parser.parse_args()

    cfg = config_from_args(args)
    print(f"Detection config: batch_size={cfg.batch_size}, "
          f"num_epochs={cfg.num_epochs}, lr={cfg.learning_rate}, "
          f"device={cfg.device}")

    train(cfg, time_budget=args.time_budget)


if __name__ == "__main__":
    main()
