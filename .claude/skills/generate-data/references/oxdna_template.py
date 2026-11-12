#!/usr/bin/env python3
# Tested with: oxpy (oxDNA 3.6.1), oxDNA-analysis-tools==2.2
# This is a REFERENCE TEMPLATE — do not copy verbatim. Adapt for the specific problem.
"""oxDNA simulation reference template for the ML pipeline.

This template demonstrates a simple DNA duplex melting simulation.
Adapt the topology, sequence, and parameters to match your problem.

Two approaches shown:
  1. Using oxpy Python bindings (preferred, in-process)
  2. Using subprocess + oxDNA-analysis-tools (fallback, file-based)

Interface contract:
  - Reads config from problem/problem_definition.yaml -> data_generation section
  - Outputs .npz files to data/raw/ with naming trajectory_XXXX.npz
  - Each .npz contains: positions [T, N, 3], orientations [T, N, 3, 3] (optional)
"""
import os
import yaml
import numpy as np


def load_config(config_path="problem/problem_definition.yaml"):
    """Load the data_generation section from the problem definition YAML."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg["data_generation"]


def generate_topology_and_config(cfg, seed):
    """Generate oxDNA topology and initial configuration files.

    ADAPT THIS for your specific DNA/RNA structure:
    - Double-stranded DNA: two complementary strands
    - DNA origami: scaffold + staples topology
    - Single-stranded: one strand with specific sequence
    - RNA: use RNA2 interaction type
    """
    num_strands = cfg.get("num_strands", 2)
    seq_length = cfg.get("sequence_length", 20)

    # --- Generate topology file ---
    # Format: total_nucleotides num_strands
    # Then per nucleotide: strand_id base 3prime_neighbor 5prime_neighbor
    total_nucs = num_strands * seq_length

    topo_lines = [f"{total_nucs} {num_strands}"]
    bases = "ATCG"
    rng = np.random.default_rng(seed)

    for strand_id in range(1, num_strands + 1):
        for pos in range(seq_length):
            nuc_idx = (strand_id - 1) * seq_length + pos
            base = bases[rng.integers(4)]

            # 3' neighbor (-1 for end) and 5' neighbor (-1 for end)
            n3 = nuc_idx - 1 if pos > 0 else -1
            n5 = nuc_idx + 1 if pos < seq_length - 1 else -1

            topo_lines.append(f"{strand_id} {base} {n3} {n5}")

    # --- Generate initial configuration ---
    # Place nucleotides along a helix or random coil
    # Format: timestep, box, energy header, then position + orientation per nucleotide
    box_side = max(50.0, seq_length * 2.0)  # Ensure box is large enough

    config_lines = [
        f"t = 0",
        f"b = {box_side} {box_side} {box_side}",
        f"E = 0 0 0",
    ]

    for strand_id in range(num_strands):
        for pos in range(seq_length):
            # Simple linear arrangement — oxDNA will equilibrate
            x = strand_id * 2.0 - (num_strands - 1)
            y = pos * 0.7  # ~0.7 oxDNA length units per base
            z = 0.0

            # Base vector (pointing direction), normal, velocity, angular velocity
            config_lines.append(
                f"{x} {y} {z} 1 0 0 0 0 1 0 0 0 0 0 0"
            )

    return "\n".join(topo_lines), "\n".join(config_lines), box_side


def generate_input_file(cfg, topology_file, config_file, traj_file, box_side):
    """Generate oxDNA input file.

    ADAPT THIS for your simulation type:
    - sim_type: MD (molecular dynamics) or MC (Monte Carlo)
    - interaction_type: DNA, DNA2, RNA, RNA2
    - thermostat: john, bussi, brownian
    """
    T_celsius = cfg.get("temperature_celsius", 37.0)
    T_sim = (T_celsius + 273.15) / 3000.0  # oxDNA reduced temperature

    salt = cfg.get("salt_concentration", 1.0)

    input_content = f"""backend = CPU
backend_precision = double
sim_type = {cfg.get("sim_type", "MD")}
interaction_type = {cfg.get("interaction_type", "DNA2")}

steps = {cfg.get("num_steps_per_trajectory", 1000000)}
dt = 0.003

T = {T_sim:.6f}
salt_concentration = {salt}
box_side = {box_side}

topology = {topology_file}
conf_file = {config_file}
trajectory_file = {traj_file}

print_conf_interval = {cfg.get("print_conf_interval", 10000)}
print_energy_every = {cfg.get("print_conf_interval", 10000)}
time_scale = linear
refresh_vel = 1
thermostat = john

verlet_skin = 0.5"""
    return input_content


def run_with_oxpy(cfg, trajectory_id, seed):
    """Run simulation using oxpy Python bindings (preferred approach).

    Requires oxpy to be installed (built from oxDNA source with -DPython=ON).
    """
    import oxpy

    # Generate files
    topo_str, conf_str, box_side = generate_topology_and_config(cfg, seed)

    work_dir = f"data/raw/oxdna_work_{trajectory_id:04d}"
    os.makedirs(work_dir, exist_ok=True)

    topo_file = os.path.join(work_dir, "topology.top")
    conf_file = os.path.join(work_dir, "init.conf")
    traj_file = os.path.join(work_dir, "trajectory.dat")
    input_file = os.path.join(work_dir, "input")

    with open(topo_file, "w") as f:
        f.write(topo_str)
    with open(conf_file, "w") as f:
        f.write(conf_str)

    input_str = generate_input_file(cfg, topo_file, conf_file, traj_file, box_side)
    with open(input_file, "w") as f:
        f.write(input_str)

    # Run simulation
    with oxpy.Context():
        manager = oxpy.OxpyManager(input_file)
        manager.run_complete()

    # Parse trajectory
    positions = parse_oxdna_trajectory(traj_file, cfg)

    return positions


def run_with_subprocess(cfg, trajectory_id, seed):
    """Fallback: run oxDNA as a subprocess.

    Use this if oxpy is not available but the oxDNA binary is installed.
    """
    import subprocess

    topo_str, conf_str, box_side = generate_topology_and_config(cfg, seed)

    work_dir = f"data/raw/oxdna_work_{trajectory_id:04d}"
    os.makedirs(work_dir, exist_ok=True)

    topo_file = os.path.join(work_dir, "topology.top")
    conf_file = os.path.join(work_dir, "init.conf")
    traj_file = os.path.join(work_dir, "trajectory.dat")
    input_file = os.path.join(work_dir, "input")

    with open(topo_file, "w") as f:
        f.write(topo_str)
    with open(conf_file, "w") as f:
        f.write(conf_str)

    input_str = generate_input_file(cfg, topo_file, conf_file, traj_file, box_side)
    with open(input_file, "w") as f:
        f.write(input_str)

    subprocess.run(["oxDNA", input_file], check=True, cwd=work_dir)

    positions = parse_oxdna_trajectory(traj_file, cfg)
    return positions


def parse_oxdna_trajectory(traj_file, cfg):
    """Parse oxDNA text trajectory file into numpy arrays.

    oxDNA trajectory format:
      Line 1: t = <timestep>
      Line 2: b = <Lx> <Ly> <Lz>
      Line 3: E = <Etot> <U> <K>
      Then N lines of: pos(3) a1(3) a3(3) v(3) L(3) — 15 values per nucleotide
    """
    num_strands = cfg.get("num_strands", 2)
    seq_length = cfg.get("sequence_length", 20)
    N = num_strands * seq_length

    positions_frames = []

    with open(traj_file, "r") as f:
        while True:
            header1 = f.readline()
            if not header1:
                break
            header2 = f.readline()  # box
            header3 = f.readline()  # energy

            frame_positions = []
            for _ in range(N):
                line = f.readline().strip().split()
                pos = [float(line[0]), float(line[1]), float(line[2])]
                frame_positions.append(pos)

            positions_frames.append(frame_positions)

    return np.array(positions_frames, dtype=np.float32)  # [T, N, 3]


def main():
    cfg = load_config()
    raw_dir = cfg.get("raw_dir", "data/raw")
    os.makedirs(raw_dir, exist_ok=True)

    num_traj = cfg["num_trajectories"]
    base_seed = cfg.get("seed", 42)

    # Try oxpy first, fall back to subprocess
    try:
        import oxpy
        use_oxpy = True
        print("Using oxpy Python bindings")
    except ImportError:
        use_oxpy = False
        print("oxpy not found, falling back to subprocess mode")

    print(f"Running {num_traj} oxDNA trajectories...")

    for i in range(num_traj):
        if use_oxpy:
            positions = run_with_oxpy(cfg, i, base_seed + i)
        else:
            positions = run_with_subprocess(cfg, i, base_seed + i)

        out_path = os.path.join(raw_dir, f"trajectory_{i:04d}.npz")
        np.savez_compressed(out_path, positions=positions)
        print(f"  Saved {out_path} — shape {positions.shape}")

    print(f"Done. {num_traj} trajectories in {raw_dir}/")


if __name__ == "__main__":
    main()
