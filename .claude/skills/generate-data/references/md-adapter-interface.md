# MD Adapter Interface

This document defines the standard contract that all external simulation engine adapters (HOOMD-blue, oxDNA, future engines) must follow when integrating into the ML pipeline. Any script that wraps an external simulation engine for data generation must conform to these interfaces.

---

## Script Contract: simulate_data.py

The simulation script is the bridge between the pipeline's YAML config and the external engine.

### Input

- Must read configuration from `problem/problem_definition.yaml`, specifically the `data_generation` section.
- All simulation parameters (particle count, box size, timestep, temperature, etc.) come from YAML -- the script must not hardcode physics parameters.

### Engine Invocation

- Must call the external engine's **Python API** (preferred) or invoke it via **subprocess** if no Python bindings exist.
- The engine import should be guarded with a clear error message if the package is not installed.

### Output

- Must write `.npz` files to `data/raw/` with naming convention:
  - `trajectory_XXXX.npz` for trajectory-based data (e.g., tracking, dynamics)
  - `sample_XXXXX.npz` for independent samples (e.g., classification, static configs)
- Zero-padded index (4 or 5 digits) for consistent sorting.

### Required .npz Contents

Each `.npz` file must contain at minimum:

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `positions` | `[T, N, D]` | float32 | Particle coordinates per frame |
| `types` | `[N]` | int32 | Particle type indices (optional) |
| `box` | `[D]` | float32 | Simulation box dimensions (optional, used for validation) |
| `metadata` | dict | — | Simulation parameters for reproducibility |

Where:
- `T` = number of time frames (1 for static snapshots)
- `N` = number of particles
- `D` = spatial dimensions (2 or 3)

The `metadata` dict should include at minimum: `engine`, `engine_version`, `timestep`, `temperature`, `num_steps`, and any other parameters needed to reproduce the simulation.

### Optional Direct Mode

For large simulations where `.npz` intermediates would be prohibitively large, `simulate_data.py` MAY write HDF5 directly (skipping the `.npz` stage). If using direct mode:

- Output goes to `data/train.h5` and `data/val.h5` directly.
- `preprocess.py` is skipped entirely.
- The script must handle the train/val split itself, respecting `train_fraction` and `seed` from YAML.
- The HDF5 format must match one of the formats in `data-format.md` or the coordinates format below.

---

## Script Contract: preprocess.py

The preprocessing script converts raw simulation output into ML-ready HDF5 datasets.

### Input

- Reads `.npz` files from `data/raw/`.
- Reads `train_fraction` and `seed` from `problem/problem_definition.yaml` for reproducible splitting.

### Output

- Writes `data/train.h5` and `data/val.h5`.
- Output format depends on the ML task:
  - **Tracking tasks**: Render particle positions into 2D images (see Format 1 in `data-format.md`).
  - **Classification tasks**: Generate labeled crops or images (see Format 2 in `data-format.md`).
  - **Regression / coordinate tasks**: Use the coordinates HDF5 format (see Output Format Contract below).

### Splitting Rules

- Split at the **sample level** (i.e., per trajectory or per independent sample), never at the frame level.
- Use `numpy.random.default_rng(seed)` for reproducible shuffling before splitting.
- Typical split: 80% train, 20% validation (controlled by `train_fraction`).

---

## Dependencies

### Declaration

Adapters declare their required packages in the YAML config:

```yaml
data_generation:
  simulation_type: hoomd_lj
  engine_dependencies:
    - hoomd>=4.0
    - gsd>=3.0
```

### Pipeline Install Flow

The pipeline handles dependencies with a detect-propose-confirm-install-verify pattern:

1. **Detect**: Check if each package in `engine_dependencies` is importable.
2. **Propose**: List missing packages and their versions to the user.
3. **Confirm**: Ask for user confirmation before installing (never auto-install without consent).
4. **Install**: Run `pip install <package>` (or conda if specified).
5. **Verify**: Re-import to confirm installation succeeded.

---

## Simulation Error Recovery Table

When a simulation fails, match the error against this table before escalating.

| Error Pattern | Likely Cause | Auto-Fix | Tier |
|---|---|---|---|
| `OverlapError` / force divergence at step 0 | Particles too close at initialization | Reduce density or use soft potential warmup | 1 |
| NaN in energy / temperature | Timestep too large or bad parameters | Halve timestep, re-run | 1 |
| `RuntimeError: particles outside box` | Box too small for dynamics | Increase `box_size` by 2x | 1 |
| Temperature blowup (T >> target) | Thermostat instability | Switch integrator or reduce timestep | 1 |
| CUDA OOM during simulation | Too many particles for GPU memory | Reduce `num_particles` or switch to CPU | 1 |
| Topology errors (oxDNA) | Invalid strand connectivity | Regenerate topology file | 1 |
| Simulation hangs / no output | Unknown | Check logs, reduce `num_steps`, re-run | 2 |

Tier 1 fixes can be applied autonomously. Tier 2 issues require logging and may need escalation via the Graduated Response Protocol.

---

## Output Format Contract

### Image-based tasks

When the ML task operates on images (tracking, classification), `preprocess.py` renders particle positions into 2D images and outputs one of the standard HDF5 formats defined in `data-format.md`.

### Coordinate-based tasks

When the ML task works on raw coordinates (force prediction, dynamics modeling, energy regression), use this HDF5 format:

```
/coordinates    float32  [N, T, M, D]    Particle positions (D=2 or 3)
/types          int32    [N, M]          Particle type indices (optional)
/box            float32  [D]             Simulation box dimensions (optional)
/features       float32  [N, T, M, F]   Per-particle features (optional)
/labels         varies   [N, ...]        Task-dependent labels (optional)
/energies       float32  [N, T]          System energy per frame (optional)
```

Where:
- `N` = number of samples (trajectories or independent configurations)
- `T` = number of time frames
- `M` = number of particles
- `D` = spatial dimensions (2 or 3)
- `F` = number of per-particle feature channels

All arrays must satisfy the common requirements from `data-format.md`: no NaN/Inf values, at least 10 samples per split, and sample-level splitting.

---

## Future Engines

To add a new simulation engine (e.g., LAMMPS, GROMACS, OpenMM), follow these steps:

1. **Create a simulation template**: `.claude/skills/generate-data/references/<engine>_template.py` — a reference `simulate_data.py` using the engine's API, conforming to the script contract above.
2. **Create a preprocess template**: `.claude/skills/generate-data/references/<engine>_preprocess_template.py` — a reference `preprocess.py` for the engine's raw output format.
3. **Register the simulation type**: Add the `simulation_type` value to the dispatch table in `generate-data/SKILL.md`.
4. **Extend the YAML schema**: Add engine-specific YAML fields in `setup-problem/references/problem-definition-schema.md`.
5. **Document dependencies**: Add dependency check and install commands in `external-engines.md`.
6. **Update skill triggers**: Add relevant trigger words to the `generate-data/SKILL.md` frontmatter so the skill activates for the new engine.
