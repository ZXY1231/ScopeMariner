#!/usr/bin/env python3
# Tested with: oxpy (oxDNA 3.6.1), oxDNA-analysis-tools==2.2
# This is a REFERENCE TEMPLATE — do not copy verbatim. Adapt for the specific problem.
"""oxDNA preprocessing reference template.

Converts .npz trajectory files from oxDNA simulation into HDF5 training data.

Two output modes:
  Mode A (images): Render nucleotide positions -> 2D images for structure detection
  Mode B (coordinates): Package positions directly for folding prediction / classification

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


def render_structure_to_image(positions, image_size=64, sigma=1.0):
    """Render a coarse-grained DNA structure as a 2D image.

    ADAPT THIS for your visualization needs.
    Projects 3D nucleotide positions onto 2D and renders with Gaussian blobs.
    """
    # Project to 2D (x, y)
    pos_2d = positions[:, :2]

    # Normalize to image coordinates
    pmin = pos_2d.min(axis=0)
    pmax = pos_2d.max(axis=0)
    extent = max(pmax - pmin) + 2 * sigma
    center = (pmin + pmax) / 2

    image = np.zeros((image_size, image_size), dtype=np.float32)

    for pos in pos_2d:
        px = int(((pos[0] - center[0]) / extent + 0.5) * image_size)
        py = int(((pos[1] - center[1]) / extent + 0.5) * image_size)

        if 0 <= px < image_size and 0 <= py < image_size:
            y_grid, x_grid = np.ogrid[
                max(0, py - 5) : min(image_size, py + 5),
                max(0, px - 5) : min(image_size, px + 5),
            ]
            psf = np.exp(
                -((x_grid - px) ** 2 + (y_grid - py) ** 2) / (2 * sigma**2)
            )
            image[
                max(0, py - 5) : min(image_size, py + 5),
                max(0, px - 5) : min(image_size, px + 5),
            ] += psf

    return image


def preprocess_as_coordinates(npz_files, cfg):
    """Mode B: Package nucleotide coordinates directly.

    Output: /coordinates [N, T, M, 3], optionally /labels
    """
    all_coords = []
    for path in npz_files:
        data = np.load(path)
        all_coords.append(data["positions"])  # [T, N_nucleotides, 3]

    coordinates = np.stack(all_coords).astype(np.float32)
    return {"coordinates": coordinates}


def preprocess_as_images(npz_files, cfg):
    """Mode A: Render structures as 2D images.

    Output: /images [N, T, H, W]
    """
    image_size = cfg.get("image_size", 64)
    all_images = []

    for path in npz_files:
        data = np.load(path)
        positions = data["positions"]  # [T, N_nucleotides, 3]
        T = positions.shape[0]

        frames = []
        for t in range(T):
            img = render_structure_to_image(positions[t], image_size=image_size)
            frames.append(img)

        all_images.append(np.stack(frames))

    images = np.stack(all_images).astype(np.float32)  # [N, T, H, W]
    return {"images": images}


def write_hdf5(data_dict, path, indices):
    """Write selected samples to an HDF5 file."""
    with h5py.File(path, "w") as f:
        for key, arr in data_dict.items():
            f.create_dataset(key, data=arr[indices], compression="gzip")
    print(f"  Wrote {path} — {len(indices)} samples")


def main():
    cfg = load_config()
    raw_dir = cfg.get("raw_dir", "data/raw")
    train_path = cfg.get("train_path", "data/train.h5")
    val_path = cfg.get("val_path", "data/val.h5")
    train_frac = cfg.get("train_fraction", 0.8)
    seed = cfg.get("seed", 42)

    output_mode = cfg.get("output_mode", "coordinates")

    npz_files = sorted(glob.glob(os.path.join(raw_dir, "trajectory_*.npz")))
    if not npz_files:
        raise FileNotFoundError(f"No trajectory files found in {raw_dir}")

    print(f"Preprocessing {len(npz_files)} oxDNA trajectories (mode={output_mode})...")

    if output_mode == "images":
        data = preprocess_as_images(npz_files, cfg)
    else:
        data = preprocess_as_coordinates(npz_files, cfg)

    N = len(npz_files)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(N)
    n_train = int(N * train_frac)

    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    write_hdf5(data, train_path, indices[:n_train])
    write_hdf5(data, val_path, indices[n_train:])

    print(f"Done. Train: {n_train}, Val: {N - n_train}")


if __name__ == "__main__":
    main()
