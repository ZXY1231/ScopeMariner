#!/usr/bin/env python3
"""
classification.py — Self-contained image classification template.

Single-file template for the llm-autonomous-ml-framework.
ResNet-style architecture with residual blocks, cross-entropy loss,
and full training/inference loop.

Generates synthetic data when no real data path is provided,
enabling smoke tests without external files.

Output format is compatible with collect_results.py.

Usage:
    python classification.py --num_epochs 20 --batch_size 32 --learning_rate 0.001
    python classification.py --num_epochs 1 --batch_size 4  # smoke test
    python classification.py --data_dir /path/to/data --num_classes 5
"""

import argparse
import math
import os
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

# ============================================================================
# -- Config --
# ============================================================================


@dataclass
class Config:
    """All hyperparameters and paths in one place."""

    # Data
    data_dir: Optional[str] = None
    train_h5_path: Optional[str] = None
    val_h5_path: Optional[str] = None
    h5_images_key: str = "images"
    h5_labels_key: str = "labels"
    h5_class_names_key: str = "class_names"
    image_size: int = 64
    num_classes: int = 10
    num_channels: int = 3
    synthetic_train_size: int = 2000
    synthetic_val_size: int = 400
    val_split: float = 0.2

    # Model
    num_res_blocks: int = 3
    base_channels: int = 64
    dropout: float = 0.1

    # Training
    batch_size: int = 32
    num_epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    time_budget: float = float(os.environ.get('TIME_BUDGET', '300'))

    # Paths
    save_dir: str = "checkpoints"
    model_name: str = "classification_best.pt"

    @property
    def model_path(self) -> str:
        return os.path.join(self.save_dir, self.model_name)


# ============================================================================
# -- Dataset --
# ============================================================================


class SyntheticClassificationDataset(Dataset):
    """Random synthetic image classification data for smoke tests.

    Generates images with class-dependent patterns so the model can
    learn something meaningful even on synthetic data.
    """

    def __init__(self, size: int, image_size: int, num_channels: int,
                 num_classes: int, seed: int = 42):
        super().__init__()
        self.size = size
        self.image_size = image_size
        self.num_channels = num_channels
        self.num_classes = num_classes

        gen = torch.Generator().manual_seed(seed)
        self.labels = torch.randint(0, num_classes, (size,), generator=gen)

        # Pre-generate all images: class-conditioned Gaussian blobs
        self.images = torch.randn(
            size, num_channels, image_size, image_size, generator=gen
        ) * 0.1

        for i in range(size):
            c = self.labels[i].item()
            # Place a class-dependent pattern (frequency varies by class)
            freq = (c + 1) * 2.0 * math.pi / image_size
            xs = torch.arange(image_size, dtype=torch.float32)
            pattern = torch.sin(freq * xs).unsqueeze(0).expand(image_size, -1)
            if c % 2 == 0:
                pattern = pattern.t()
            self.images[i, 0] += pattern * 0.5

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


class ImageFolderDataset(Dataset):
    """Simple image folder dataset.

    Expects structure:
        data_dir/
            class_0/
                img001.png
                ...
            class_1/
                ...
    """

    def __init__(self, data_dir: str, image_size: int):
        super().__init__()
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self.samples = []
        self.class_names = sorted(
            d for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d))
        )
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        _IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        for class_name in self.class_names:
            class_dir = os.path.join(data_dir, class_name)
            for fname in sorted(os.listdir(class_dir)):
                if os.path.splitext(fname)[1].lower() in _IMG_EXTS:
                    self.samples.append((
                        os.path.join(class_dir, fname),
                        self.class_to_idx[class_name],
                    ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label


class HDF5ClassificationDataset(Dataset):
    """Load classification data from HDF5 files (generated by /generate-data).

    Expected HDF5 structure:
        /images       float32  [N, C, T, H, W]   Multi-channel temporal crops
        /labels       int64    [N]                Class indices
        /class_names  string   [K]                Human-readable class names

    Temporal frames are averaged to produce [N, C, H, W] input for the CNN.
    The autoloop agent can replace this with learned temporal aggregation.

    Note: Uses lazy HDF5 reads. Compatible with num_workers=0 only.
    """

    def __init__(self, h5_path: str, images_key: str = "images",
                 labels_key: str = "labels", class_names_key: str = "class_names"):
        super().__init__()
        import h5py
        self.h5_path = h5_path
        self.images_key = images_key
        self.labels_key = labels_key
        with h5py.File(h5_path, 'r') as f:
            self.size = f[images_key].shape[0]
            self.ndim = len(f[images_key].shape)
            if class_names_key in f:
                self.class_names = [
                    name.decode() if isinstance(name, bytes) else name
                    for name in f[class_names_key][:]
                ]
                self.num_classes = len(self.class_names)
            else:
                self.class_names = None
                self.num_classes = int(f[labels_key][:].max()) + 1
        self._file = None

    def _open(self):
        if self._file is None:
            import h5py
            self._file = h5py.File(self.h5_path, 'r')

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        self._open()
        image = self._file[self.images_key][idx]  # [C, T, H, W] or [C, H, W]
        if self.ndim == 5:
            image = image.mean(axis=1)  # average over T -> [C, H, W]
        label = int(self._file[self.labels_key][idx])
        return torch.from_numpy(image.astype('float32')), label

    def __del__(self):
        if self._file is not None:
            self._file.close()


# ============================================================================
# -- Model --
# ============================================================================


class ResidualBlock(nn.Module):
    """Basic residual block with two 3x3 convolutions and skip connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + identity)
        return out


class ResNetClassifier(nn.Module):
    """ResNet-style classifier built from residual blocks.

    Architecture:
        stem (conv+bn+relu+pool) -> res_blocks (with downsampling) -> gap -> fc
    """

    def __init__(self, config: Config):
        super().__init__()
        c = config.base_channels

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(config.num_channels, c, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        # Residual blocks with channel doubling and spatial downsampling
        blocks = []
        in_ch = c
        for i in range(config.num_res_blocks):
            out_ch = c * (2 ** i)
            stride = 1 if i == 0 else 2
            blocks.append(ResidualBlock(in_ch, out_ch, stride=stride,
                                        dropout=config.dropout))
            in_ch = out_ch
        self.res_blocks = nn.Sequential(*blocks)
        self._final_channels = in_ch

        # Classification head
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_ch, config.num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns logits of shape [B, num_classes]."""
        x = self.stem(x)
        x = self.res_blocks(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ============================================================================
# -- Loss --
# ============================================================================


class ClassificationLoss(nn.Module):
    """Cross-entropy loss with optional label smoothing."""

    def __init__(self, num_classes: int, label_smoothing: float = 0.0):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        return self.criterion(logits, targets)


# ============================================================================
# -- Training --
# ============================================================================


def compute_metrics(logits: torch.Tensor, targets: torch.Tensor,
                    num_classes: int):
    """Compute precision, recall, F1 (macro-averaged), and accuracy."""
    preds = logits.argmax(dim=1)
    correct = (preds == targets)
    accuracy = correct.float().mean().item()

    # Per-class precision, recall, F1
    precisions = []
    recalls = []
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().float()
        fp = ((preds == c) & (targets != c)).sum().float()
        fn = ((preds != c) & (targets == c)).sum().float()
        p = (tp / (tp + fp)).item() if (tp + fp) > 0 else 0.0
        r = (tp / (tp + fn)).item() if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    macro_precision = sum(precisions) / num_classes
    macro_recall = sum(recalls) / num_classes
    macro_f1 = sum(f1s) / num_classes

    return {
        'precision': macro_precision,
        'recall': macro_recall,
        'f1': macro_f1,
        'accuracy': accuracy,
        'rmse': 1.0 - accuracy,  # Map accuracy into RMSE field (lower=better)
    }


def train_one_epoch(model, loader, criterion, optimizer, device, config):
    """Run one training epoch. Returns average loss and total grad norm."""
    model.train()
    total_loss = 0.0
    total_grad_norm = 0.0
    num_batches = 0
    all_logits = []
    all_targets = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.grad_clip_norm
        )
        optimizer.step()

        total_loss += loss.item()
        total_grad_norm += grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
        num_batches += 1

        all_logits.append(logits.detach().cpu())
        all_targets.append(labels.detach().cpu())

    avg_loss = total_loss / max(num_batches, 1)
    avg_grad_norm = total_grad_norm / max(num_batches, 1)
    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = compute_metrics(all_logits, all_targets, config.num_classes)

    return avg_loss, avg_grad_norm, metrics


@torch.no_grad()
def validate(model, loader, criterion, device, config):
    """Run validation. Returns average loss and metrics dict."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_logits = []
    all_targets = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        num_batches += 1

        all_logits.append(logits.cpu())
        all_targets.append(labels.cpu())

    avg_loss = total_loss / max(num_batches, 1)
    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = compute_metrics(all_logits, all_targets, config.num_classes)

    return avg_loss, metrics


def train(config: Config):
    """Full training loop with metric logging and best-model saving."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}, Total Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    # -- Data -----------------------------------------------------------
    train_h5 = config.train_h5_path or os.environ.get('TRAIN_H5_PATH') or 'data/train.h5'
    val_h5 = config.val_h5_path or os.environ.get('VAL_H5_PATH') or 'data/val.h5'

    if os.path.isfile(train_h5) and os.path.isfile(val_h5):
        print(f"Loading HDF5 data:")
        train_ds = HDF5ClassificationDataset(
            train_h5, images_key=config.h5_images_key,
            labels_key=config.h5_labels_key,
            class_names_key=config.h5_class_names_key)
        val_ds = HDF5ClassificationDataset(
            val_h5, images_key=config.h5_images_key,
            labels_key=config.h5_labels_key,
            class_names_key=config.h5_class_names_key)
        config.num_classes = train_ds.num_classes
        import h5py
        with h5py.File(train_h5, 'r') as f:
            shape = f[config.h5_images_key].shape
            config.num_channels = shape[1]
            config.image_size = shape[-1]
        print(f"  Train: {train_h5} ({len(train_ds)} samples)")
        print(f"  Val: {val_h5} ({len(val_ds)} samples)")
    elif config.data_dir and os.path.isdir(config.data_dir):
        print(f"Loading data from: {config.data_dir}")
        full_dataset = ImageFolderDataset(config.data_dir, config.image_size)
        config.num_classes = len(full_dataset.class_names)
        val_size = int(len(full_dataset) * config.val_split)
        train_size = len(full_dataset) - val_size
        train_ds, val_ds = random_split(
            full_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )
    else:
        print("No data provided — using synthetic data.")
        train_ds = SyntheticClassificationDataset(
            config.synthetic_train_size, config.image_size,
            config.num_channels, config.num_classes, seed=42,
        )
        val_ds = SyntheticClassificationDataset(
            config.synthetic_val_size, config.image_size,
            config.num_channels, config.num_classes, seed=123,
        )

    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size,
                            shuffle=False, num_workers=0)

    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
    print(f"Classes: {config.num_classes}, Image size: {config.image_size}")

    # -- Model, loss, optimizer -----------------------------------------
    model = ResNetClassifier(config).to(device)
    criterion = ClassificationLoss(config.num_classes)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")

    os.makedirs(config.save_dir, exist_ok=True)
    best_val_loss = float('inf')
    best_f1 = 0.0
    _loop_start = time.time()

    # -- Epoch loop -----------------------------------------------------
    for epoch in range(1, config.num_epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()

        train_loss, grad_norm, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, config
        )
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, config
        )

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        # -- Print in collect_results.py format -------------------------
        print(f"Epoch {epoch}:")
        print(f"  Train Loss: {train_loss:.4f} (MSE: 0.0000)")
        print(f"  Val Loss: {val_loss:.4f} (MSE: 0.0000)")
        print(f"  [TASK] Precision: {val_metrics['precision']:.2f}, "
              f"Recall: {val_metrics['recall']:.2f}, "
              f"F1: {val_metrics['f1']:.2f}, "
              f"RMSE: {val_metrics['rmse']:.4f}")
        print(f"  LR: {current_lr:.8f}, GradNorm: {grad_norm:.4f}")
        print(f"  Time: {elapsed:.1f}s, "
              f"Train Acc: {train_metrics['accuracy']:.4f}, "
              f"Val Acc: {val_metrics['accuracy']:.4f}")
        if torch.cuda.is_available():
            print(f"  [GPU] Mem: {torch.cuda.max_memory_allocated()/1e9:.2f}GB, Reserved: {torch.cuda.memory_reserved()/1e9:.2f}GB")

        # -- Save best model --------------------------------------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
                'config': config,
            }, config.model_path)
            print(f"  Saved best model: {config.model_path}, "
                  f"val_loss: {best_val_loss:.4f}")

        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']

        # Check time budget
        if config.time_budget is not None and time.time() - _loop_start >= config.time_budget:
            print(f"Time budget reached after epoch {epoch}")
            break

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")
    # Machine-readable summary lines for autoloop grep
    print(f"val_loss: {best_val_loss:.6f}")
    print(f"best_f1: {best_f1:.4f}")
    return model


# ============================================================================
# -- Main --
# ============================================================================


def inference(config: Config, images: torch.Tensor):
    """Load best model and run inference on a batch of images.

    Args:
        config: Config with model_path pointing to saved checkpoint.
        images: Tensor of shape [B, C, H, W].

    Returns:
        Predicted class indices [B] and probabilities [B, num_classes].
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResNetClassifier(config).to(device)

    checkpoint = torch.load(config.model_path, map_location=device,
                            weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    with torch.no_grad():
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

    return preds.cpu(), probs.cpu()


def main():
    parser = argparse.ArgumentParser(
        description="Image classification with ResNet-style model"
    )
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--grad_clip_norm', type=float, default=5.0)
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--image_size', type=int, default=64)
    parser.add_argument('--num_channels', type=int, default=3)
    parser.add_argument('--num_res_blocks', type=int, default=3)
    parser.add_argument('--base_channels', type=int, default=64)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--inference_only', action='store_true',
                        help='Run inference on synthetic data using saved model')
    parser.add_argument('--time_budget', type=float, default=None,
                        help='Wall-clock training time budget in seconds')
    parser.add_argument('--train_h5_path', type=str, default=None,
                        help='Path to training HDF5 file (overrides TRAIN_H5_PATH env var)')
    parser.add_argument('--val_h5_path', type=str, default=None,
                        help='Path to validation HDF5 file (overrides VAL_H5_PATH env var)')
    parser.add_argument('--h5_images_key', type=str, default=None,
                        help='HDF5 dataset key for images (default: images)')
    parser.add_argument('--h5_labels_key', type=str, default=None,
                        help='HDF5 dataset key for labels (default: labels)')
    parser.add_argument('--h5_class_names_key', type=str, default=None,
                        help='HDF5 dataset key for class names (default: class_names)')

    args = parser.parse_args()

    config = Config(
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        grad_clip_norm=args.grad_clip_norm,
        num_classes=args.num_classes,
        image_size=args.image_size,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        base_channels=args.base_channels,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        train_h5_path=args.train_h5_path,
        val_h5_path=args.val_h5_path,
        h5_images_key=args.h5_images_key or 'images',
        h5_labels_key=args.h5_labels_key or 'labels',
        h5_class_names_key=args.h5_class_names_key or 'class_names',
    )
    if args.time_budget is not None:
        config.time_budget = args.time_budget

    if args.inference_only:
        print("Running inference on synthetic batch...")
        test_images = torch.randn(8, config.num_channels,
                                  config.image_size, config.image_size)
        preds, probs = inference(config, test_images)
        for i in range(len(preds)):
            conf = probs[i, preds[i]].item()
            print(f"  Sample {i}: class {preds[i].item()} "
                  f"(confidence: {conf:.3f})")
    else:
        train(config)


if __name__ == '__main__':
    main()
