#!/usr/bin/env python3
"""Preprocess raw trajectories into training-ready HDF5 files.

Reads parameters from problem/problem_definition.yaml (data_generation section).
Loads .npz trajectory files from raw_dir, renders microscopy-like images using
a Gaussian PSF model, and outputs HDF5 files matching the data-format.md spec.

Output HDF5 structure:
    /images          float32  [N, T, H, W]
    /positions       float32  [N, T, max_particles, 3]
    /existence       float32  [N, T, max_particles]
    /num_particles   int32    [N, T]

Split is at trajectory level (not frame level) to prevent data leakage.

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


def render_image(positions, existence, cfg):
    """Render a single frame: 2D microscopy image from 3D particle positions.

    Args:
        positions: [max_particles, 3] in nm (x, y, z)
        existence: [max_particles] binary mask
        cfg: data_generation config dict

    Returns:
        image: [H, W] float32 rendered image
    """
    fov_px = cfg["fov_pixels"]
    pixel_size = cfg["pixel_size"]
    sigma_px = cfg["psf_sigma_px"]
    intensity = cfg["signal_intensity"]
    z_focus = cfg["z_focus_width"]
    noise_std = cfg["background_noise"]

    image = np.zeros((fov_px, fov_px), dtype=np.float32)

    # Pixel coordinate grid (centers)
    yy, xx = np.mgrid[0:fov_px, 0:fov_px].astype(np.float32)
    # Convert to nm (pixel center)
    xx_nm = (xx + 0.5) * pixel_size
    yy_nm = (yy + 0.5) * pixel_size

    active = np.where(existence > 0.5)[0]
    for idx in active:
        px, py, pz = positions[idx]

        # Z-dependent intensity: particles near focal plane are brighter
        z_factor = np.exp(-(pz / z_focus) ** 2) if z_focus > 0 else 1.0

        # 2D Gaussian PSF centered on particle's (x, y) position
        sigma_nm = sigma_px * pixel_size
        dx = xx_nm - px
        dy = yy_nm - py
        psf = np.exp(-(dx ** 2 + dy ** 2) / (2.0 * sigma_nm ** 2))

        image += intensity * z_factor * psf

    # Add detector noise
    if noise_std > 0:
        image += np.random.normal(0, noise_std, size=image.shape).astype(np.float32)

    # Clip to non-negative
    np.clip(image, 0, None, out=image)

    return image


def render_trajectory(positions, existence, cfg):
    """Render all frames of a trajectory.

    Args:
        positions: [T, max_particles, 3]
        existence: [T, max_particles]
        cfg: config dict

    Returns:
        images: [T, H, W] float32
    """
    T = positions.shape[0]
    fov_px = cfg["fov_pixels"]
    images = np.zeros((T, fov_px, fov_px), dtype=np.float32)
    for t in range(T):
        images[t] = render_image(positions[t], existence[t], cfg)
    return images


def main():
    parser = argparse.ArgumentParser(description="Preprocess trajectories into HDF5")
    parser.add_argument("--config", default="problem/problem_definition.yaml",
                        help="Path to problem definition YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = cfg.get("raw_dir", "data/raw")
    train_path = cfg.get("train_path", "data/train.h5")
    val_path = cfg.get("val_path", "data/val.h5")
    train_frac = cfg.get("train_fraction", 0.8)
    seed = cfg.get("seed", 42)

    # Find all trajectory files
    pattern = os.path.join(raw_dir, "trajectory_*.npz")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"ERROR: No trajectory files found matching {pattern}")
        print(f"  Run simulate_data.py first to generate raw trajectories.")
        sys.exit(1)

    print(f"Found {len(files)} trajectory files in {raw_dir}/")

    # Load all trajectories
    all_positions = []
    all_existence = []
    all_num_particles = []

    for fpath in files:
        data = np.load(fpath)
        all_positions.append(data["positions"])
        all_existence.append(data["existence"])
        all_num_particles.append(data["num_particles"])

    positions = np.stack(all_positions, axis=0)    # [N, T, max_p, 3]
    existence = np.stack(all_existence, axis=0)    # [N, T, max_p]
    num_particles = np.stack(all_num_particles, axis=0)  # [N, T]

    N = positions.shape[0]
    print(f"Loaded {N} trajectories, shape: positions={positions.shape}, existence={existence.shape}")

    # Render images for all trajectories
    print("Rendering microscopy images...")
    fov_px = cfg["fov_pixels"]
    T = positions.shape[1]
    images = np.zeros((N, T, fov_px, fov_px), dtype=np.float32)

    # Set seed for reproducible noise
    np.random.seed(seed)

    for i in range(N):
        images[i] = render_trajectory(positions[i], existence[i], cfg)
        if (i + 1) % max(1, N // 10) == 0 or i == 0:
            print(f"  [{i+1}/{N}] rendered")

    # Train/val split at trajectory level
    rng = np.random.default_rng(seed)
    indices = rng.permutation(N)
    n_train = int(N * train_frac)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    print(f"Split: {len(train_idx)} train, {len(val_idx)} val (fraction={train_frac})")

    # Ensure output directories exist
    for path in [train_path, val_path]:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

    # Write HDF5 files
    for path, idx, label in [(train_path, train_idx, "Train"), (val_path, val_idx, "Val")]:
        with h5py.File(path, "w") as f:
            f.create_dataset("images", data=images[idx].astype(np.float32))
            f.create_dataset("positions", data=positions[idx].astype(np.float32))
            f.create_dataset("existence", data=existence[idx].astype(np.float32))
            f.create_dataset("num_particles", data=num_particles[idx].astype(np.int32))
        size_mb = os.path.getsize(path) / 1e6
        print(f"  {label}: {path} ({len(idx)} samples, {size_mb:.1f} MB)")

    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
