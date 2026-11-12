#!/usr/bin/env python3
"""Simulate Brownian particles with reversible aggregation dynamics.

Reads all parameters from problem/problem_definition.yaml (data_generation section).
Outputs .npz trajectory files to the configured raw_dir.

Each .npz contains:
    positions:     [T, max_particles, 3]  float32  (x, y, z in nm)
    existence:     [T, max_particles]     float32  (1.0 = exists, 0.0 = empty slot)
    num_particles: [T]                    int32    (actual count per frame)

Invariant: sum(existence[t]) == num_particles[t] for all t.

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


def simulate_trajectory(cfg, rng):
    """Simulate one trajectory of Brownian particles with aggregation."""
    T = cfg["frames_per_trajectory"]
    max_p = cfg["max_particles"]
    p_min, p_max = cfg["particle_range"]
    pixel_size = cfg["pixel_size"]
    fov_px = cfg["fov_pixels"]
    fov_nm = fov_px * pixel_size  # physical FOV size in nm
    z_lo, z_hi = cfg["z_range"]
    diff = cfg["diffusion_coeff"]
    dt = cfg["dt"]
    step_std = np.sqrt(2.0 * diff * dt)  # Brownian step std in nm
    agg_radius = cfg["aggregation_radius"]
    p_agg = cfg["p_aggregate"]
    p_disagg = cfg["p_disaggregate"]

    positions = np.zeros((T, max_p, 3), dtype=np.float32)
    existence = np.zeros((T, max_p), dtype=np.float32)
    num_particles = np.zeros(T, dtype=np.int32)

    # --- Frame 0: initialize random particle count and positions ---
    n0 = rng.integers(p_min, p_max + 1)
    num_particles[0] = n0
    existence[0, :n0] = 1.0
    positions[0, :n0, 0] = rng.uniform(0, fov_nm, size=n0)  # x
    positions[0, :n0, 1] = rng.uniform(0, fov_nm, size=n0)  # y
    positions[0, :n0, 2] = rng.uniform(z_lo, z_hi, size=n0)  # z

    # Track which particles are in an aggregate (clustered)
    clustered = np.zeros(max_p, dtype=bool)

    for t in range(1, T):
        # Start from previous frame
        n_prev = num_particles[t - 1]
        pos = positions[t - 1].copy()
        ex = existence[t - 1].copy()

        # --- Brownian diffusion for existing particles ---
        active = ex > 0.5
        n_active = int(active.sum())
        if n_active > 0:
            noise = rng.normal(0, step_std, size=(max_p, 3)).astype(np.float32)
            pos[active] += noise[active]

        # --- Reflect at boundaries ---
        # x, y: [0, fov_nm]
        for dim in [0, 1]:
            below = pos[:, dim] < 0
            pos[below, dim] = -pos[below, dim]
            above = pos[:, dim] > fov_nm
            pos[above, dim] = 2 * fov_nm - pos[above, dim]
        # z: [z_lo, z_hi]
        below_z = pos[:, 2] < z_lo
        pos[below_z, 2] = 2 * z_lo - pos[below_z, 2]
        above_z = pos[:, 2] > z_hi
        pos[above_z, 2] = 2 * z_hi - pos[above_z, 2]

        # --- Aggregation: nearby unclustered particles can cluster ---
        active_idx = np.where(active)[0]
        for i in range(len(active_idx)):
            for j in range(i + 1, len(active_idx)):
                pi, pj = active_idx[i], active_idx[j]
                if clustered[pi] and clustered[pj]:
                    continue
                dist = np.linalg.norm(pos[pi, :2] - pos[pj, :2])
                if dist < agg_radius and rng.random() < p_agg:
                    clustered[pi] = True
                    clustered[pj] = True

        # --- Disaggregation: clustered particles can separate ---
        for idx in active_idx:
            if clustered[idx] and rng.random() < p_disagg:
                clustered[idx] = False

        # --- Birth/death: particle count can change within range ---
        # Small probability of gaining or losing one particle per frame
        n_current = n_active
        if rng.random() < 0.02 and n_current < p_max and n_current < p_max:
            new_n = min(n_current + 1, p_max)
            if new_n <= p_max and new_n <= p_max:
                # Find an empty slot
                empty_slots = np.where(ex < 0.5)[0]
                if len(empty_slots) > 0:
                    slot = empty_slots[0]
                    ex[slot] = 1.0
                    pos[slot, 0] = rng.uniform(0, fov_nm)
                    pos[slot, 1] = rng.uniform(0, fov_nm)
                    pos[slot, 2] = rng.uniform(z_lo, z_hi)
                    n_current += 1

        if rng.random() < 0.02 and n_current > p_min:
            # Remove a random active particle
            active_now = np.where(ex > 0.5)[0]
            if len(active_now) > p_min:
                remove = rng.choice(active_now)
                ex[remove] = 0.0
                pos[remove] = 0.0
                clustered[remove] = False
                n_current -= 1

        # Clamp count to valid range
        n_current = int(ex.sum())
        if n_current < p_min:
            # Add particles to meet minimum
            deficit = p_min - n_current
            empty_slots = np.where(ex < 0.5)[0][:deficit]
            for slot in empty_slots:
                ex[slot] = 1.0
                pos[slot, 0] = rng.uniform(0, fov_nm)
                pos[slot, 1] = rng.uniform(0, fov_nm)
                pos[slot, 2] = rng.uniform(z_lo, z_hi)
            n_current = int(ex.sum())

        # Zero out positions for non-existent particles
        inactive = ex < 0.5
        pos[inactive] = 0.0

        positions[t] = pos
        existence[t] = ex
        num_particles[t] = int(ex.sum())

    return positions, existence, num_particles


def main():
    parser = argparse.ArgumentParser(description="Simulate Brownian particle trajectories")
    parser.add_argument("--config", default="problem/problem_definition.yaml",
                        help="Path to problem definition YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = cfg.get("raw_dir", "data/raw")
    num_traj = cfg["num_trajectories"]
    seed = cfg.get("seed", 42)

    os.makedirs(raw_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    print(f"Simulating {num_traj} trajectories (seed={seed})...")
    print(f"  frames_per_trajectory={cfg['frames_per_trajectory']}, max_particles={cfg['max_particles']}")
    print(f"  particle_range={cfg['particle_range']}, FOV={cfg['fov_pixels']*cfg['pixel_size']:.0f} nm")

    for i in range(num_traj):
        positions, existence, num_particles = simulate_trajectory(cfg, rng)

        # Verify invariant
        for t in range(positions.shape[0]):
            assert int(existence[t].sum()) == num_particles[t], \
                f"Invariant violated: traj={i}, t={t}, sum(exist)={existence[t].sum()}, num_p={num_particles[t]}"

        out_path = os.path.join(raw_dir, f"trajectory_{i:04d}.npz")
        np.savez_compressed(out_path,
                            positions=positions,
                            existence=existence,
                            num_particles=num_particles)

        if (i + 1) % max(1, num_traj // 10) == 0 or i == 0:
            print(f"  [{i+1}/{num_traj}] saved {out_path}")

    print(f"Done. {num_traj} trajectories saved to {raw_dir}/")


if __name__ == "__main__":
    main()
