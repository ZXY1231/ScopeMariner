#!/usr/bin/env python3
# Tested with: hoomd==4.8.2, gsd==3.3.1 — HOOMD v4 API (v3 is incompatible)
# This is a REFERENCE TEMPLATE — do not copy verbatim. Adapt for the specific problem.
"""HOOMD-blue preprocessing reference template.

Converts .npz trajectory files from HOOMD simulation into HDF5 training data.

Two output modes:
  Mode A (images): Render particle positions -> 2D images for tracking/detection tasks
  Mode B (coordinates): Package positions directly for regression/graph-neural-net tasks

Adapt the mode and rendering logic to match your ML task.
"""
import os
import glob
import yaml
import numpy as np
import h5py


def load_config(config_path="problem/problem_definition.yaml"):
    """Load the data_generation section from the problem definition YAML."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg["data_generation"]


def render_frame_to_image(positions_2d, fov_size, image_size, psf_sigma=1.5):
    """Render particle positions as a 2D microscopy-like image.

    ADAPT THIS for your imaging physics:
    - PSF model (Gaussian, Airy, etc.)
    - Noise model (Poisson, Gaussian, etc.)
    - Contrast mechanism (bright-field, fluorescence, scattering)

    Args:
        positions_2d: [N, 2] array of (x, y) positions in simulation units
        fov_size: Physical size of the field of view
        image_size: Output image size in pixels
        psf_sigma: Point spread function width in pixels

    Returns:
        image: [image_size, image_size] float32 array
    """
    image = np.zeros((image_size, image_size), dtype=np.float32)
    scale = image_size / fov_size

    for pos in positions_2d:
        px = int((pos[0] + fov_size / 2) * scale)
        py = int((pos[1] + fov_size / 2) * scale)

        if 0 <= px < image_size and 0 <= py < image_size:
            # Gaussian PSF — replace with your imaging model
            y_grid, x_grid = np.ogrid[
                max(0, py - 10) : min(image_size, py + 10),
                max(0, px - 10) : min(image_size, px + 10),
            ]
            psf = np.exp(
                -((x_grid - px) ** 2 + (y_grid - py) ** 2) / (2 * psf_sigma**2)
            )
            image[
                max(0, py - 10) : min(image_size, py + 10),
                max(0, px - 10) : min(image_size, px + 10),
            ] += psf

    return image


def preprocess_as_images(npz_files, cfg):
    """Mode A: Convert trajectories to rendered images.

    Use for tracking, detection, or image-based tasks.
    Output format: /images [N,T,H,W], /positions [N,T,M,3], /existence [N,T,M]
    """
    fov_size = cfg.get("box_size", [20.0])[0]
    image_size = cfg.get("fov_pixels", 64)

    all_images = []
    all_positions = []

    for path in npz_files:
        data = np.load(path)
        positions = data["positions"]  # [T, N, 3]
        T, N, D = positions.shape

        frames = []
        for t in range(T):
            img = render_frame_to_image(positions[t, :, :2], fov_size, image_size)
            frames.append(img)

        all_images.append(np.stack(frames))  # [T, H, W]
        all_positions.append(positions)

    images = np.stack(all_images).astype(np.float32)  # [N_traj, T, H, W]
    positions = np.stack(all_positions).astype(np.float32)  # [N_traj, T, M, 3]
    existence = np.ones(positions.shape[:-1], dtype=np.float32)  # all exist
    num_particles = np.full(
        positions.shape[:2], positions.shape[2], dtype=np.int32
    )

    return {
        "images": images,
        "positions": positions,
        "existence": existence,
        "num_particles": num_particles,
    }


def preprocess_as_coordinates(npz_files, cfg):
    """Mode B: Package coordinates directly.

    Use for regression, classification, or graph-neural-network tasks.
    Output format: /coordinates [N,T,M,D], /types [N,M], optionally /labels [N,...]
    """
    all_coords = []
    all_types = []
    all_boxes = []

    for path in npz_files:
        data = np.load(path)
        all_coords.append(data["positions"])  # [T, N, D]
        all_types.append(
            data.get(
                "types",
                np.zeros(data["positions"].shape[1], dtype=np.int32),
            )
        )
        if "box" in data:
            all_boxes.append(data["box"])

    coordinates = np.stack(all_coords).astype(np.float32)  # [N_traj, T, M, D]
    types = np.stack(all_types).astype(np.int32)  # [N_traj, M]

    result = {"coordinates": coordinates, "types": types}
    if all_boxes:
        result["box"] = np.stack(all_boxes).astype(np.float32)

    return result


def write_hdf5(data_dict, path, indices):
    """Write selected samples to an HDF5 file."""
    with h5py.File(path, "w") as f:
        for key, arr in data_dict.items():
            if key == "box":
                f.create_dataset(key, data=arr[0])  # box is same for all
            else:
                f.create_dataset(key, data=arr[indices], compression="gzip")
    print(f"  Wrote {path} — {len(indices)} samples")


def main():
    cfg = load_config()
    raw_dir = cfg.get("raw_dir", "data/raw")
    train_path = cfg.get("train_path", "data/train.h5")
    val_path = cfg.get("val_path", "data/val.h5")
    train_frac = cfg.get("train_fraction", 0.8)
    seed = cfg.get("seed", 42)

    # ADAPT THIS: Choose mode based on your ML task
    output_mode = cfg.get("output_mode", "coordinates")  # or "images"

    npz_files = sorted(glob.glob(os.path.join(raw_dir, "trajectory_*.npz")))
    if not npz_files:
        raise FileNotFoundError(f"No trajectory files found in {raw_dir}")

    print(f"Preprocessing {len(npz_files)} trajectories (mode={output_mode})...")

    if output_mode == "images":
        data = preprocess_as_images(npz_files, cfg)
    else:
        data = preprocess_as_coordinates(npz_files, cfg)

    # Train/val split at trajectory level
    N = len(npz_files)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(N)
    n_train = int(N * train_frac)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    write_hdf5(data, train_path, train_idx)
    write_hdf5(data, val_path, val_idx)

    print(f"Done. Train: {len(train_idx)}, Val: {len(val_idx)}")


if __name__ == "__main__":
    main()
