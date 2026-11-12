#!/usr/bin/env python3
"""Simulate multi-modal microscopy data for particle classification.

Reads all parameters from problem/problem_definition.yaml (data_generation section).
Generates per-particle crop sequences with class labels for classification tasks.

Supports dual-channel imaging (e.g., scattering + fluorescence) with
class-specific optical properties.

Each output .npz contains:
    scattering:   [T_scat, crop_size, crop_size]   float32  scattering channel crops
    fluorescence: [T_fluor, crop_size, crop_size]   float32  fluorescence channel crops
    label:        int                                         class index
    class_name:   str                                         human-readable class name

Usage:
    python problem/simulate_data.py
    python problem/simulate_data.py --config path/to/problem_definition.yaml
"""

import argparse
import os
import sys

import numpy as np
import yaml


def load_config(config_path="problem/problem_definition.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    dg = cfg["data_generation"]
    return dg


def compute_iscat_contrast(diameter_nm, material):
    """Compute iSCAT contrast based on particle polarizability.

    iSCAT contrast is proportional to polarizability, which scales as d^3
    for small dielectric particles. Gold has higher polarizability due to
    plasmonic enhancement.
    """
    # Relative polarizability (arbitrary units, physically motivated)
    if material == "gold":
        # Gold: plasmonic enhancement, ~5x higher polarizability than PS
        alpha = 5.0 * (diameter_nm / 100.0) ** 3
    elif material == "polystyrene":
        alpha = 1.0 * (diameter_nm / 100.0) ** 3
    elif material == "protein":
        # Proteins: lower refractive index contrast, ~0.3x of PS
        alpha = 0.3 * (diameter_nm / 100.0) ** 3
    else:
        alpha = 1.0 * (diameter_nm / 100.0) ** 3

    # iSCAT signal: interferometric, proportional to polarizability
    # Add sign: gold gives negative contrast, dielectrics positive
    if material == "gold":
        return -alpha * 50.0  # negative contrast for gold
    return alpha * 50.0


def compute_fluorescence_intensity(diameter_nm, material, fluorescent):
    """Compute fluorescence intensity for a particle.

    Returns 0 if the particle is not fluorescent (e.g., gold).
    For fluorescent particles, intensity scales with volume (uniformly labeled).
    """
    if not fluorescent:
        return 0.0

    if material == "protein":
        # Proteins: fluorescence from attached label, roughly proportional to mass
        # Convert kDa-equivalent diameter to intensity
        return 0.8 * (diameter_nm / 50.0) ** 2
    else:
        # Polystyrene: volume-labeled, intensity ~ d^3
        return 1.0 * (diameter_nm / 100.0) ** 3


def render_psf_crop(center_offset, sigma_px, intensity, crop_size, rng):
    """Render a Gaussian PSF spot on a crop image.

    Args:
        center_offset: (dx, dy) offset from crop center in pixels
        sigma_px: PSF sigma in pixels
        intensity: peak intensity
        crop_size: size of the square crop
        rng: numpy random generator

    Returns:
        crop: [crop_size, crop_size] float32
    """
    yy, xx = np.mgrid[0:crop_size, 0:crop_size].astype(np.float32)
    cx = crop_size / 2.0 + center_offset[0]
    cy = crop_size / 2.0 + center_offset[1]

    psf = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma_px ** 2))
    crop = intensity * psf

    return crop.astype(np.float32)


def simulate_particle_trajectory(cfg, particle_class, rng):
    """Simulate one particle's trajectory and render crops.

    Args:
        cfg: data_generation config dict
        particle_class: dict with {name, material, diameter_nm, fluorescent, label}
        rng: numpy random generator

    Returns:
        scattering_crops: [T_scat, crop_size, crop_size]
        fluorescence_crops: [T_fluor, crop_size, crop_size]
    """
    crop_size = cfg["crop_size"]
    scat_frames = cfg["scattering_frames"]
    fluor_frames = cfg["fluorescence_frames"]
    pixel_size_nm = cfg["pixel_size_nm"]
    na = cfg["na"]
    wavelength_nm = cfg.get("wavelength_nm", 532.0)
    scat_noise = cfg.get("scattering_noise_std", 0.01)
    fluor_noise = cfg.get("fluorescence_noise_std", 0.005)

    # PSF sigma in pixels: sigma = 0.21 * lambda / NA / pixel_size
    psf_sigma_px = 0.21 * wavelength_nm / na / pixel_size_nm

    # Compute optical properties for this particle class
    scat_contrast = compute_iscat_contrast(
        particle_class["diameter_nm"], particle_class["material"]
    )
    fluor_intensity = compute_fluorescence_intensity(
        particle_class["diameter_nm"],
        particle_class["material"],
        particle_class["fluorescent"],
    )

    # Diffusion coefficient scales inversely with diameter (Stokes-Einstein)
    # D = kT / (3 * pi * eta * d)
    # Use relative diffusion: smaller particles diffuse faster
    base_diff_px = cfg.get("diffusion_coeff_px", 0.5)  # pixels per frame at 100nm
    diff_px = base_diff_px * (100.0 / particle_class["diameter_nm"])
    step_std = np.sqrt(2.0 * diff_px)  # 2D Brownian step std in pixels

    # Simulate Brownian motion within the crop (small offsets from center)
    # The particle stays roughly centered but jitters due to diffusion
    max_offset = crop_size / 4.0  # don't let particle drift too far from center

    # Generate trajectory at scattering frame rate (highest rate)
    positions = np.zeros((scat_frames, 2), dtype=np.float32)
    pos = np.array([0.0, 0.0], dtype=np.float32)  # start at center

    for t in range(scat_frames):
        positions[t] = pos
        step = rng.normal(0, step_std, size=2).astype(np.float32)
        pos = pos + step
        # Reflect at boundaries
        for dim in range(2):
            if pos[dim] > max_offset:
                pos[dim] = 2 * max_offset - pos[dim]
            elif pos[dim] < -max_offset:
                pos[dim] = -2 * max_offset - pos[dim]

    # Render scattering crops at full frame rate
    scattering_crops = np.zeros((scat_frames, crop_size, crop_size), dtype=np.float32)
    # iSCAT: background (reference) + scattering signal
    background_level = 1.0  # normalized reference beam
    for t in range(scat_frames):
        psf = render_psf_crop(positions[t], psf_sigma_px, abs(scat_contrast), crop_size, rng)
        if scat_contrast < 0:
            # Negative contrast (gold): signal subtracts from background
            scattering_crops[t] = background_level - psf
        else:
            scattering_crops[t] = background_level + psf
        # Add shot noise
        scattering_crops[t] += rng.normal(0, scat_noise, size=(crop_size, crop_size)).astype(np.float32)

    # Render fluorescence crops at lower frame rate
    # Subsample positions to match fluorescence frame rate
    frame_ratio = scat_frames // fluor_frames
    fluorescence_crops = np.zeros((fluor_frames, crop_size, crop_size), dtype=np.float32)

    for t in range(fluor_frames):
        scat_t = t * frame_ratio  # corresponding scattering frame
        if fluor_intensity > 0:
            psf = render_psf_crop(positions[scat_t], psf_sigma_px * 1.2, fluor_intensity, crop_size, rng)
            fluorescence_crops[t] = psf
        # Add noise (even for non-fluorescent particles — detector noise)
        fluorescence_crops[t] += rng.normal(0, fluor_noise, size=(crop_size, crop_size)).astype(np.float32)

    # Clip to non-negative
    np.clip(scattering_crops, 0, None, out=scattering_crops)
    np.clip(fluorescence_crops, 0, None, out=fluorescence_crops)

    return scattering_crops, fluorescence_crops


def main():
    parser = argparse.ArgumentParser(description="Simulate multi-modal particle data")
    parser.add_argument("--config", default="problem/problem_definition.yaml",
                        help="Path to problem definition YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = cfg.get("raw_dir", "data/raw")
    num_samples = cfg["num_samples"]
    seed = cfg.get("seed", 42)
    particle_classes = cfg["particle_classes"]

    os.makedirs(raw_dir, exist_ok=True)

    rng = np.random.default_rng(seed)

    # Assign labels to particle classes
    for i, pc in enumerate(particle_classes):
        pc["label"] = i

    n_classes = len(particle_classes)
    samples_per_class = num_samples // n_classes

    print(f"Simulating {num_samples} samples across {n_classes} classes (seed={seed})...")
    print(f"  crop_size={cfg['crop_size']}, scat_frames={cfg['scattering_frames']}, fluor_frames={cfg['fluorescence_frames']}")
    print(f"  Classes: {[pc['name'] for pc in particle_classes]}")

    sample_idx = 0
    for pc in particle_classes:
        # Give extra samples to last class to handle rounding
        n_for_class = samples_per_class if pc["label"] < n_classes - 1 else num_samples - sample_idx

        for j in range(n_for_class):
            scat, fluor = simulate_particle_trajectory(cfg, pc, rng)

            out_path = os.path.join(raw_dir, f"sample_{sample_idx:05d}.npz")
            np.savez_compressed(
                out_path,
                scattering=scat,
                fluorescence=fluor,
                label=np.int64(pc["label"]),
                class_name=pc["name"],
            )

            sample_idx += 1
            if sample_idx % max(1, num_samples // 10) == 0 or sample_idx == 1:
                print(f"  [{sample_idx}/{num_samples}] class={pc['name']}, saved {out_path}")

    print(f"Done. {sample_idx} samples saved to {raw_dir}/")


if __name__ == "__main__":
    main()
