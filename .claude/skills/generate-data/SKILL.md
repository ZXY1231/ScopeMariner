---
name: generate-data
description: Generate synthetic training data for the ML pipeline. Autonomously runs the full data generation workflow — reads config from YAML, deploys bundled simulation and preprocessing scripts, executes the pipeline, validates output, and reports results. Supports multiple problem types (tracking, classification) by dispatching to the appropriate simulation backend based on the `simulation_type` field in data_generation config. Also supports external simulation engines (HOOMD-blue, oxDNA) for molecular dynamics data. Use this skill whenever the user mentions "generate data", "create dataset", "training data", "simulate particles", "I need data to train", "TRAIN_H5_PATH", "no HDF5 files", "HOOMD", "hoomd-blue", "oxDNA", "molecular dynamics", "MD simulation", "coarse-grained simulation", "DNA origami simulation", or asks how to set up data for the pipeline. Also use when a FileNotFoundError for data paths appears during training, or when experiments-plan.json references data that doesn't exist yet.
---

# Generate Training Data — Autonomous Skill

You are the orchestrator. Read the config, deploy the bundled scripts, run the pipeline, validate, and report. Do not just guide — execute everything.

This skill bundles tested reference scripts for multiple problem types and supports external simulation engines (HOOMD-blue, oxDNA) via reference templates. The correct simulation backend is selected based on the `simulation_type` field in `data_generation`. Bundled scripts read parameters from YAML directly; external engine scripts are written by this skill using reference templates as guides.

## Supported Simulation Types

| `simulation_type` | Simulation Script | Preprocess Script | Output Format |
|---|---|---|---|
| `brownian_tracking` (default) | `simulate_data.py` | `preprocess_data.py` | images [N,T,H,W], positions, existence |
| `multi_modal_classification` | `simulate_classification.py` | `preprocess_classification.py` | images [N,2,T,H,W], labels [N], class_names |
| `hoomd_md` | Written from reference template | Written from reference template | coordinates [N,T,M,D] or images (configurable) |
| `oxdna` | Written from reference template | Written from reference template | coordinates [N,T,M,D] or images (configurable) |
| `custom` | Written by this skill from physics_description | Written by this skill | Problem-specific |

If `simulation_type` is not specified, it is inferred from `problem_type` in the YAML:
- `tracking` → `brownian_tracking`
- `classification` → `multi_modal_classification`
- `detection` → `brownian_tracking`
- Others → `brownian_tracking` (fallback)

**Keyword-based suggestion** (when `simulation_type` is not set AND `physics_description` exists):

If the `physics_description` or `problem_analysis` fields contain domain keywords, **SUGGEST** (do NOT auto-select) an external engine:
- Keywords: `molecular dynamics`, `lennard-jones`, `pair potential`, `hoomd`, `coarse-grained`, `colloids`, `self-assembly`, `polymer melt` → SUGGEST `hoomd_md`
- Keywords: `DNA origami`, `nucleotide`, `base pair`, `oxDNA`, `hybridization`, `double helix`, `DNA nanotechnology` → SUGGEST `oxdna`

**IMPORTANT**: Do NOT auto-select. Print the suggestion and ask the user to confirm:
> "Based on your problem description, I'd recommend using HOOMD-blue (`simulation_type: hoomd_md`). This requires the `hoomd` and `gsd` packages. Use this engine? [y/n]"

If the user declines, fall through to the `custom` branch.

## Phase 0 — Context Gathering

Run ALL of these before doing anything else:

1. **Read YAML config**:
   ```
   Read problem/problem_definition.yaml
   ```
   Extract the `data_generation` section. If it's missing or empty (`{}`), STOP and tell the user: "Your problem_definition.yaml needs a `data_generation` section with simulation parameters. Run /setup-problem to populate it, or add parameters manually."

2. **Determine simulation type**:
   ```
   simulation_type = data_generation.get("simulation_type")
   if not simulation_type:
       simulation_type = infer from problem_type (see table above)
   ```

3. **Read HDF5 spec** (for understanding the output format):
   ```
   Read .claude/skills/generate-data/references/data-format.md
   ```

4. **Check Python dependencies** — run as a single check:
   ```bash
   python -c "import numpy, h5py, yaml; print('OK')" 2>&1
   ```
   If it fails, install: `pip install numpy h5py pyyaml`

4b. **Check engine dependencies** (only for external simulation engines):

   For `hoomd_md`:
   ```bash
   python -c "import hoomd; print(f'HOOMD {hoomd.version.version}')" 2>&1
   python -c "import gsd.hoomd; print('GSD OK')" 2>&1
   ```

   For `oxdna`:
   ```bash
   python -c "import oxpy; print('oxpy OK')" 2>&1
   ```

   If the check fails, follow the Auto-Install Protocol:
   ```
   Read .claude/skills/generate-data/references/external-engines.md
   ```
   1. Print: "<ENGINE> not found. Required packages: <list>"
   2. Show recommended install command (e.g., `conda install -c conda-forge hoomd gsd`)
   3. Ask user: "Run this install command? [y/n]"
   4. If confirmed, run install. If declined or oxpy (requires source build), print manual instructions and STOP.
   5. Re-run dependency check. If still fails, print docs link and STOP.

5. **Check for existing scripts and data**:
   ```bash
   ls problem/simulate_data.py problem/preprocess.py data/train.h5 data/val.h5 2>&1
   ```
   Use the decision table below.

**Decision table after Phase 0:**

| Scripts exist? | Data exists? | Action |
|---|---|---|
| No | No | Phase 1 (deploy scripts) → Phase 2 (run) → Phase 3 (validate) |
| No | Yes | Phase 1 → ask user: "Data exists but scripts are missing. Regenerate or keep existing data?" |
| Yes | No | Skip to Phase 2 (run existing scripts) |
| Yes | Yes | Ask user: "Both scripts and data already exist. Regenerate? (This overwrites data/)" |

## Phase 1 — Deploy or Design Simulation Scripts

### For bundled types (`brownian_tracking`, `multi_modal_classification`)

Select and copy the correct scripts based on `simulation_type`:

**For `brownian_tracking`:**
```bash
cp .claude/skills/generate-data/scripts/simulate_data.py problem/simulate_data.py
cp .claude/skills/generate-data/scripts/preprocess_data.py problem/preprocess.py
```

**For `multi_modal_classification`:**
```bash
cp .claude/skills/generate-data/scripts/simulate_classification.py problem/simulate_data.py
cp .claude/skills/generate-data/scripts/preprocess_classification.py problem/preprocess.py
```

Note: both types deploy to the same filenames (`problem/simulate_data.py` and `problem/preprocess.py`) so the rest of the pipeline works identically.

### For external MD engines (`hoomd_md`, `oxdna`)

When `simulation_type` matches a known external MD engine, write simulation wrapper scripts from reference templates.

1. **Read the MD adapter interface**:
   ```
   Read .claude/skills/generate-data/references/md-adapter-interface.md
   ```

2. **Read the engine-specific reference template**:
   - For `hoomd_md`:
     ```
     Read .claude/skills/generate-data/references/hoomd_template.py
     Read .claude/skills/generate-data/references/hoomd_preprocess_template.py
     ```
   - For `oxdna`:
     ```
     Read .claude/skills/generate-data/references/oxdna_template.py
     Read .claude/skills/generate-data/references/oxdna_preprocess_template.py
     ```

3. **Read domain context** from YAML:
   - `data_generation` section for engine-specific parameters
   - `physics_description` for domain context (what physics to simulate)
   - `problem_analysis` for understanding what the ML model needs

4. **WRITE `problem/simulate_data.py`**:
   - Use the reference template as a **guide**, NOT a verbatim copy
   - Customize pair potentials, integrators, particle types, etc. based on YAML config
   - Must follow the MD adapter interface contract (read YAML, output `.npz` to `data/raw/`)
   - Must read all parameters from `problem/problem_definition.yaml`
   - Include physics reasoning as comments

5. **WRITE `problem/preprocess.py`**:
   - Use the preprocess reference template as a guide
   - Check `output_mode` in YAML: `"coordinates"` → package positions directly; `"images"` → render as 2D images
   - Output format must match what the model's Dataset class expects
   - Output `data/train.h5` and `data/val.h5`

6. **Verify syntax**:
   ```bash
   python -m py_compile problem/simulate_data.py && python -m py_compile problem/preprocess.py && echo "OK"
   ```

7. **Run a small test** (5-10 trajectories) to verify before running full pipeline.

Note: Simulations always run locally in v1 (`python problem/simulate_data.py`). SLURM simulation support is planned for v2.

### For `custom` simulation type — Custom Simulation Design

When `simulation_type` is `"custom"` or doesn't match any bundled type, design simulation code from scratch:

1. **Read the physics description**:
   - `data_generation.physics_description` from YAML (populated by setup-problem from the Problem Analysis)
   - `problem_analysis` section from YAML (for broader context)
   - CLAUDE.md Architecture Summary + domain notes

2. **REASON about what physics the simulation needs**:
   - What objects exist and how do they move/interact?
   - What interactions matter (binding, diffusion, growth, decay)?
   - What imaging physics converts 3D reality to 2D images (PSF, contrast, noise)?
   - What simplifications are acceptable vs misleading? (refer to Problem Analysis section 4)

3. **WRITE `problem/simulate_data.py` from scratch**:
   - Must read parameters from `problem/problem_definition.yaml`
   - Must output `.npz` files to `data/raw/`
   - Include the physics reasoning as comments in the code
   - Each `.npz` file should contain arrays matching what the model expects

4. **WRITE `problem/preprocess.py` from scratch**:
   - Must read `.npz` files from `data/raw/`
   - Must output `data/train.h5` and `data/val.h5`
   - Split by `train_fraction` from YAML config
   - HDF5 keys must match what the model's Dataset class expects

5. **Verify**:
   ```bash
   python -m py_compile problem/simulate_data.py && python -m py_compile problem/preprocess.py && echo "OK"
   ```

6. **Run a small test** (10 samples) to verify the simulation produces valid data before running the full pipeline.

Why copy instead of run in-place? The `problem/` copies become part of the project — they're committed to git so the pipeline is reproducible without Claude. The skill bundle is the source of truth for bundled types; custom scripts are authored directly.

### Verify syntax (all types):
```bash
python -m py_compile problem/simulate_data.py && python -m py_compile problem/preprocess.py && echo "OK"
```

## Phase 2 — Execute Pipeline

Run each step sequentially. Check for errors after each.

### Step 1: Create output directories
```bash
mkdir -p data/raw
```

### Step 2: Simulate data
```bash
python problem/simulate_data.py
```

**For `brownian_tracking`**: Expected `.npz` trajectory files in `data/raw/`. Count matches `num_trajectories`.
**For `multi_modal_classification`**: Expected `.npz` sample files in `data/raw/`. Count matches `num_samples`.
**For `hoomd_md` / `oxdna`**: Expected `.npz` trajectory files in `data/raw/`. Count matches `num_trajectories`. Check for simulation-specific errors — see the error recovery table in `.claude/skills/generate-data/references/md-adapter-interface.md`.

If it fails — check the error:
- `ModuleNotFoundError` → install missing package
- `MemoryError` → reduce `num_trajectories` or `num_samples` in YAML
- `KeyError` → YAML `data_generation` section is missing required fields for this simulation_type
- `AssertionError` → bug in simulation; read traceback, fix `problem/simulate_data.py`, re-run

### Step 3: Preprocess into HDF5
```bash
python problem/preprocess.py
```
Expected: `data/train.h5` and `data/val.h5` created. Console shows sample counts and file sizes.

If it fails:
- "No files found" → Step 2 didn't complete; re-run simulation
- Shape errors → check that `.npz` arrays match expected shapes
- HDF5 write errors → check disk space, permissions

### Step 4: Validate
```bash
python framework/data_generation/validate_dataset.py data/train.h5 data/val.h5
```
The validation script auto-detects the data format (tracking vs classification) and runs the appropriate checks. If it exits 0, all checks passed — proceed to Phase 3.

If validation fails, read which specific check failed, fix the issue in the relevant script, and re-run from the appropriate step.

## Phase 3 — Report and Configure

Print a summary:

```
Data Generation Summary
=======================
| Phase      | Status | Details                           |
|------------|--------|-----------------------------------|
| Context    | PASS   | YAML loaded, type=<simulation_type> |
| Simulate   | PASS   | N files in data/raw/              |
| Preprocess | PASS   | train: X, val: Y samples          |
| Validate   | PASS   | all checks passed                 |

  Type:  <simulation_type>
  Train: data/train.h5 (X samples, Y.Y MB)
  Val:   data/val.h5   (X samples, Y.Y MB)
```

### Data Paths

Data is written to `data/train.h5` and `data/val.h5` — the default paths that all model templates find automatically (via a 3-tier cascade: CLI arg > env var > `data/*.h5`). No environment variable setup is needed for the standard workflow.

If your data is at a non-default path, either:
- Pass `--train_h5_path <path> --val_h5_path <path>` to the model, or
- Set `TRAIN_H5_PATH` / `VAL_H5_PATH` env vars

### Model Compatibility Check (informational)

Quick sanity check that the model template has HDF5 loading code:

```bash
grep -q "h5py\|HDF5\|H5_PATH" problem/model.py && echo "OK: model has HDF5 support" || echo "WARNING: problem/model.py may lack HDF5 loading code. The autoloop readiness gate will catch this — or re-copy the template now: cp framework/templates/<problem_type>.py problem/model.py"
```

This is a warning, not a blocker. The authoritative model-data compatibility check runs in `/autoloop` Phase 0 (Data Readiness Gate, Stage 3), which smoke-tests the model against actual data before any experiments begin.

## Error Recovery

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `ModuleNotFoundError: numpy/h5py/yaml` | Missing Python package | `pip install numpy h5py pyyaml` |
| `FileNotFoundError: problem_definition.yaml` | Wrong working directory or missing config | `cd` to project root; check file exists |
| `KeyError: 'data_generation'` | YAML missing the section | Add `data_generation` section to YAML |
| `data_generation` is `{}` (empty) | setup-problem didn't populate it | Run `/setup-problem` again or manually add simulation parameters |
| `KeyError: 'num_samples'` (classification) | Wrong simulation_type or missing fields | Check `simulation_type` matches YAML fields |
| `KeyError: 'num_trajectories'` (tracking) | Wrong simulation_type or missing fields | Check `simulation_type` matches YAML fields |
| `MemoryError` during simulation | Too many samples | Reduce `num_trajectories` or `num_samples` in YAML |
| Shape mismatch in validation | Preprocessing produced wrong shapes | Compare against `references/data-format.md`; fix preprocess.py |
| `PermissionError` on data/ | Directory permissions | `mkdir -p data/raw` explicitly |
| NaN in positions | Physics params too extreme | Reduce `diffusion_coeff` or step size |

## data_generation YAML Reference

### For `brownian_tracking`:
```yaml
data_generation:
  simulation_type: "brownian_tracking"
  num_trajectories: 200
  frames_per_trajectory: 100
  max_particles: 15
  particle_range: [3, 15]
  fov_pixels: 24
  pixel_size: 100.0       # nm per pixel
  z_range: [-500, 500]    # nm
  diffusion_coeff: 1000.0 # nm^2/s
  dt: 0.01                # seconds
  aggregation_radius: 300  # nm
  p_aggregate: 0.1
  p_disaggregate: 0.05
  psf_sigma_px: 1.5
  signal_intensity: 1.0
  z_focus_width: 300.0
  background_noise: 0.05
  train_fraction: 0.8
  seed: 42
  raw_dir: "data/raw"
  train_path: "data/train.h5"
  val_path: "data/val.h5"
```

### For `multi_modal_classification`:
```yaml
data_generation:
  simulation_type: "multi_modal_classification"
  num_samples: 800           # total samples across all classes
  crop_size: 32              # pixels per side
  scattering_frames: 100     # frames at scattering frame rate
  fluorescence_frames: 10    # frames at fluorescence frame rate
  pixel_size_nm: 60.0
  na: 1.49
  wavelength_nm: 532.0
  diffusion_coeff_px: 0.5    # Brownian diffusion in pixels/frame at 100nm diameter
  scattering_noise_std: 0.01
  fluorescence_noise_std: 0.005
  particle_classes:
    - {name: "PS_15nm", material: "polystyrene", diameter_nm: 15, fluorescent: true}
    - {name: "PS_26nm", material: "polystyrene", diameter_nm: 26, fluorescent: true}
    - {name: "PS_50nm", material: "polystyrene", diameter_nm: 50, fluorescent: true}
    - {name: "Au_15nm", material: "gold", diameter_nm: 15, fluorescent: false}
    - {name: "Au_26nm", material: "gold", diameter_nm: 26, fluorescent: false}
    - {name: "Au_50nm", material: "gold", diameter_nm: 50, fluorescent: false}
    - {name: "ProteinA_30kDa", material: "protein", diameter_nm: 5, fluorescent: true}
    - {name: "ProteinB_40kDa", material: "protein", diameter_nm: 6, fluorescent: true}
  train_fraction: 0.8
  seed: 42
  raw_dir: "data/raw"
  train_path: "data/train.h5"
  val_path: "data/val.h5"
```
