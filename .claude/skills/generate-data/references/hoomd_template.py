#!/usr/bin/env python3
# Tested with: hoomd==4.8.2, gsd==3.3.1 — HOOMD v4 API (v3 is incompatible)
# This is a REFERENCE TEMPLATE — do not copy verbatim. Adapt for the specific problem.
"""HOOMD-blue simulation reference template for the ML pipeline.

This template demonstrates a Lennard-Jones fluid simulation as a canonical example.
Adapt the physics (pair potentials, integrators, particle types) to match your problem.

Interface contract:
  - Reads config from problem/problem_definition.yaml -> data_generation section
  - Outputs .npz files to data/raw/ with naming trajectory_XXXX.npz
  - Each .npz contains: positions [T, N, D], types [N], box [D]
"""
import os
import yaml
import numpy as np


def load_config(config_path="problem/problem_definition.yaml"):
    """Load the data_generation section from the problem definition YAML."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg["data_generation"]


def run_simulation(cfg, trajectory_id, seed):
    """Run a single HOOMD-blue simulation trajectory.

    Adapt this function for your specific physics:
    - Change pair_potential for different interactions
    - Change integrator for different ensembles
    - Add custom forces, walls, external fields as needed
    """
    import hoomd
    import gsd.hoomd

    # --- Device selection ---
    # Use GPU if available, fall back to CPU
    try:
        device = hoomd.device.GPU()
    except Exception:
        device = hoomd.device.CPU()

    sim = hoomd.Simulation(device=device, seed=seed)

    # --- Create initial state ---
    N = cfg["num_particles"]
    box_size = cfg["box_size"]  # [Lx, Ly, Lz]

    snap = hoomd.Snapshot()
    snap.particles.N = N
    snap.particles.types = [p["name"] for p in cfg["particle_types"]]
    snap.configuration.box = [box_size[0], box_size[1], box_size[2], 0, 0, 0]

    # Random initial positions within the box
    rng = np.random.default_rng(seed)
    snap.particles.position[:] = rng.uniform(
        -np.array(box_size) / 2, np.array(box_size) / 2, size=(N, 3)
    )
    snap.particles.typeid[:] = 0  # All type A by default
    snap.particles.mass[:] = cfg["particle_types"][0]["mass"]

    sim.create_state_from_snapshot(snap)

    # --- Pair potential ---
    # ADAPT THIS: Change to hoomd.md.pair.Yukawa, .Morse, .WCA, etc.
    nlist = hoomd.md.nlist.Cell(buffer=0.4)
    lj = hoomd.md.pair.LJ(nlist=nlist)

    for pt in cfg["particle_types"]:
        lj.params[(pt["name"], pt["name"])] = {
            "epsilon": pt["epsilon"],
            "sigma": pt["sigma"],
        }
        lj.r_cut[(pt["name"], pt["name"])] = 2.5 * pt["sigma"]

    # --- Integrator ---
    # ADAPT THIS: Change method for different ensembles
    # NVT: ConstantVolume + thermostat
    # NPT: ConstantPressure
    # NVE: ConstantVolume without thermostat
    integrator = hoomd.md.Integrator(dt=cfg["timestep"])

    thermostat = hoomd.md.methods.thermostats.Bussi(kT=cfg["temperature"])
    nvt = hoomd.md.methods.ConstantVolume(
        filter=hoomd.filter.All(),
        thermostat=thermostat,
    )
    integrator.forces.append(lj)
    integrator.methods.append(nvt)
    sim.operations.integrator = integrator

    # --- Run and collect ---
    num_steps = cfg["num_steps_per_trajectory"]
    dump_period = cfg["dump_period"]
    num_frames = num_steps // dump_period

    positions_list = []

    for frame_idx in range(num_frames):
        sim.run(dump_period)
        snap = sim.state.get_snapshot()
        positions_list.append(snap.particles.position[:].copy())

    positions = np.array(positions_list, dtype=np.float32)  # [T, N, 3]
    types = np.array(snap.particles.typeid[:], dtype=np.int32)  # [N]
    box = np.array(box_size, dtype=np.float32)  # [3]

    return positions, types, box


def main():
    cfg = load_config()
    raw_dir = cfg.get("raw_dir", "data/raw")
    os.makedirs(raw_dir, exist_ok=True)

    num_traj = cfg["num_trajectories"]
    base_seed = cfg.get("seed", 42)

    print(f"Running {num_traj} HOOMD-blue trajectories...")

    for i in range(num_traj):
        positions, types, box = run_simulation(cfg, i, base_seed + i)

        out_path = os.path.join(raw_dir, f"trajectory_{i:04d}.npz")
        np.savez_compressed(out_path, positions=positions, types=types, box=box)
        print(f"  Saved {out_path} — shape {positions.shape}")

    print(f"Done. {num_traj} trajectories in {raw_dir}/")


if __name__ == "__main__":
    main()
