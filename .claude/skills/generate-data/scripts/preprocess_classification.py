#!/usr/bin/env python3
"""Preprocess raw classification samples into training-ready HDF5 files.

Reads parameters from problem/problem_definition.yaml (data_generation section).
Loads .npz sample files from raw_dir, stacks into arrays, and outputs HDF5 files.

Output HDF5 structure:
    /images       float32  [N, 2, T, H, W]   Per-particle crops (channel 0=scattering, 1=fluorescence)
    /labels       int64    [N]                Class index
    /class_names  bytes    [num_classes]       Human-readable class names

For channels with different frame rates, the temporal dimension T is the
scattering frame count. Fluorescence frames are repeated to match.

Split is at sample level with stratification by class.

Usage:
    python problem/preprocess.py
    python problem/preprocess.py --config path/to/problem_definition.yaml
"""

import argparse
import glob
import os
import sys

import h5py
import numpy as np
import yaml


def load_config(config_path="problem/problem_definition.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg["data_generation"]


def upsample_temporal(frames, target_T):
    """Upsample a temporal sequence to target_T frames by repeating.

    Args:
        frames: [T_low, H, W] array
        target_T: target number of frames

    Returns:
        upsampled: [target_T, H, W] array
    """
    T_low = frames.shape[0]
    if T_low == target_T:
        return frames

    # Repeat each frame to fill the gap
    ratio = target_T // T_low
    upsampled = np.repeat(frames, ratio, axis=0)

    # Handle remainder
    remainder = target_T - upsampled.shape[0]
    if remainder > 0:
        upsampled = np.concatenate([upsampled, frames[:remainder]], axis=0)

    return upsampled[:target_T]


def main():
    parser = argparse.ArgumentParser(description="Preprocess classification samples into HDF5")
    parser.add_argument("--config", default="problem/problem_definition.yaml",
                        help="Path to problem definition YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = cfg.get("raw_dir", "data/raw")
    train_path = cfg.get("train_path", "data/train.h5")
    val_path = cfg.get("val_path", "data/val.h5")
    train_frac = cfg.get("train_fraction", 0.8)
    seed = cfg.get("seed", 42)
    scat_frames = cfg["scattering_frames"]

    # Find all sample files
    pattern = os.path.join(raw_dir, "sample_*.npz")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"ERROR: No sample files found matching {pattern}")
        print(f"  Run simulate_data.py first to generate raw samples.")
        sys.exit(1)

    print(f"Found {len(files)} sample files in {raw_dir}/")

    # Load all samples
    all_scattering = []
    all_fluorescence = []
    all_labels = []
    class_names_set = {}

    for fpath in files:
        data = np.load(fpath, allow_pickle=True)
        scat = data["scattering"]  # [T_scat, H, W]
        fluor = data["fluorescence"]  # [T_fluor, H, W]
        label = int(data["label"])
        class_name = str(data["class_name"])

        # Upsample fluorescence to match scattering frame rate
        fluor_upsampled = upsample_temporal(fluor, scat_frames)

        all_scattering.append(scat)
        all_fluorescence.append(fluor_upsampled)
        all_labels.append(label)
        class_names_set[label] = class_name

    N = len(all_scattering)
    crop_size = all_scattering[0].shape[1]

    # Stack into arrays
    scattering = np.stack(all_scattering, axis=0)      # [N, T, H, W]
    fluorescence = np.stack(all_fluorescence, axis=0)   # [N, T, H, W]
    labels = np.array(all_labels, dtype=np.int64)       # [N]

    # Combine into 2-channel image: [N, 2, T, H, W]
    images = np.stack([scattering, fluorescence], axis=1)

    # Build class names array (ordered by label index)
    num_classes = max(class_names_set.keys()) + 1
    class_names = [class_names_set.get(i, f"class_{i}") for i in range(num_classes)]

    print(f"Loaded {N} samples, shape: images={images.shape}, labels={labels.shape}")
    print(f"  Classes: {class_names}")
    print(f"  Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")

    # Stratified train/val split
    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []

    for class_idx in range(num_classes):
        class_mask = labels == class_idx
        class_indices = np.where(class_mask)[0]
        rng.shuffle(class_indices)
        n_train = int(len(class_indices) * train_frac)
        train_indices.extend(class_indices[:n_train])
        val_indices.extend(class_indices[n_train:])

    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    print(f"Split: {len(train_indices)} train, {len(val_indices)} val (fraction={train_frac})")

    # Ensure output directories exist
    for path in [train_path, val_path]:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)

    # Write HDF5 files
    for path, idx, split_label in [(train_path, train_indices, "Train"), (val_path, val_indices, "Val")]:
        with h5py.File(path, "w") as f:
            f.create_dataset("images", data=images[idx].astype(np.float32))
            f.create_dataset("labels", data=labels[idx].astype(np.int64))
            # Store class names as fixed-length bytes
            dt = h5py.string_dtype()
            f.create_dataset("class_names", data=class_names, dtype=dt)
        size_mb = os.path.getsize(path) / 1e6
        print(f"  {split_label}: {path} ({len(idx)} samples, {size_mb:.1f} MB)")

    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
