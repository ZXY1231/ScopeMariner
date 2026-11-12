# Problem Definition YAML Schema

This is the complete schema for `problem/problem_definition.yaml`. The assembly pipeline (`framework/claude_protocol/assemble_claude_md.py`) reads this file to generate CLAUDE.md and experiments-plan.json.

## Full Schema

```yaml
# ============================================================================
# Problem Definition — <Project Name>
# ============================================================================

project:
  name: "<short project name>"          # Required. Used in CLAUDE.md header.
  description: "<1-2 sentence goal>"    # Required. Becomes the "Goal" line.
  branch: "main"                        # Git branch for this work.

# Options: segmentation, detection, classification, regression, tracking, custom
problem_type: "<type>"                  # Required. Drives template + default metrics.

# ---------- Data ----------
data:
  input_description: "<human-readable>"  # e.g., "3D confocal stacks, 512x512x30"
  input_shape: [N, C, H, W]             # Tensor dims. Use [] if variable.
  format: "<HDF5|TIFF|PNG|NPY|custom>"
  train_path_env: "TRAIN_H5_PATH"       # Environment variable name for train data
  val_path_env: "VAL_H5_PATH"           # Environment variable name for val data

# ---------- Data Generation ----------
# Fill if using synthetic/simulated data. Leave as {} if using real data only.
# The `simulation_type` field selects the simulation backend:
#   - "brownian_tracking": Brownian particle trajectories with aggregation
#   - "multi_modal_classification": Multi-channel per-particle crops with class labels
# If omitted, inferred from problem_type (tracking->brownian_tracking, classification->multi_modal_classification)
#
# Example for brownian_tracking:
# data_generation:
#   simulation_type: "brownian_tracking"
#   num_trajectories: 200
#   frames_per_trajectory: 100
#   max_particles: 15
#   particle_range: [3, 15]
#   fov_pixels: 24
#   pixel_size: 100.0
#   z_range: [-500, 500]
#   diffusion_coeff: 1000.0
#   dt: 0.01
#   aggregation_radius: 300
#   p_aggregate: 0.1
#   p_disaggregate: 0.05
#   psf_sigma_px: 1.5
#   signal_intensity: 1.0
#   z_focus_width: 300.0
#   background_noise: 0.05
#   train_fraction: 0.8
#   seed: 42
#
# Example for multi_modal_classification:
# data_generation:
#   simulation_type: "multi_modal_classification"
#   num_samples: 800
#   crop_size: 32
#   scattering_frames: 100
#   fluorescence_frames: 10
#   pixel_size_nm: 60.0
#   na: 1.49
#   wavelength_nm: 532.0
#   diffusion_coeff_px: 0.5
#   scattering_noise_std: 0.01
#   fluorescence_noise_std: 0.005
#   particle_classes:
#     - {name: "PS_15nm", material: "polystyrene", diameter_nm: 15, fluorescent: true}
#     - ...
#   train_fraction: 0.8
#   seed: 42
data_generation: {}
  # Add domain-specific params as needed
  # For custom simulation types, include:
  #   simulation_type: "custom"
  #   physics_description: |
  #     Free-form description populated from Problem Analysis Phase 0.5,
  #     section "What data would an ideal training set contain?"
  #     The generate-data skill uses this to design simulation code.
  #
  # --- External Simulation Engines ---
  # For molecular dynamics / coarse-grained simulations using external tools.
  # The agent writes wrapper scripts from reference templates (not copied verbatim).
  # Keyword inference is a SUGGESTION — agent must confirm with user before selecting.
  #
  # Example for hoomd_md (HOOMD-blue molecular dynamics):
  # data_generation:
  #   simulation_type: "hoomd_md"
  #   engine_dependencies: ["hoomd>=4.0", "gsd"]
  #   simulation_compute: "local"        # "local" (v1) or "slurm" (v2, placeholder)
  #   simulation_slurm:                  # only if simulation_compute: "slurm"
  #     partition: "<partition>"
  #     gpu_count: 1
  #     time_limit: "04:00:00"
  #   ensemble: "NVT"                    # NVT, NPT, NVE
  #   integrator: "langevin"             # langevin, brownian, nve
  #   pair_potential: "LJ"               # LJ, WCA, Yukawa, Morse, custom
  #   temperature: 1.0                   # reduced units or kT
  #   timestep: 0.005
  #   num_steps_per_trajectory: 100000
  #   dump_period: 1000
  #   num_particles: 500
  #   box_size: [20.0, 20.0, 20.0]
  #   particle_types:
  #     - {name: "A", mass: 1.0, sigma: 1.0, epsilon: 1.0}
  #   initial_condition: "random"        # random, lattice, custom_file
  #   output_mode: "coordinates"         # "coordinates" or "images"
  #   num_trajectories: 100
  #   train_fraction: 0.8
  #   seed: 42
  #   raw_dir: "data/raw"
  #   train_path: "data/train.h5"
  #   val_path: "data/val.h5"
  #   physics_description: "..."
  #
  # Example for oxdna (oxDNA DNA/RNA nanotechnology):
  # data_generation:
  #   simulation_type: "oxdna"
  #   engine_dependencies: ["oxpy"]
  #   simulation_compute: "local"
  #   interaction_type: "DNA2"           # DNA, DNA2, RNA, RNA2
  #   topology_source: "generate"        # generate, file
  #   topology_file: null                # path if topology_source: "file"
  #   sequence_length: 20
  #   num_strands: 2
  #   temperature_celsius: 37.0
  #   salt_concentration: 1.0            # [NaCl] in M
  #   sim_type: "MD"                     # MD or MC
  #   num_steps_per_trajectory: 1000000
  #   print_conf_interval: 10000
  #   output_mode: "coordinates"         # "coordinates" or "images"
  #   num_trajectories: 50
  #   train_fraction: 0.8
  #   seed: 42
  #   raw_dir: "data/raw"
  #   train_path: "data/train.h5"
  #   val_path: "data/val.h5"
  #   physics_description: "..."
  #
  # Generic field for all external engines:
  #   engine_dependencies: ["package>=version", ...]  # Used by auto-install protocol

# ---------- Problem Analysis ----------
# Persisted understanding from the setup-problem skill's Phase 0.5 analysis.
# This is populated automatically and validated by the researcher before proceeding.
# Downstream skills (generate-data, autoloop) use this for domain-aware decisions.
# Optional — old YAMLs without this field use current behavior.
problem_analysis:
  what_is_measured: ""          # Physical objects, properties, scale, contrast mechanism
  what_makes_it_hard: ""        # Why a simple baseline can't solve it
  key_inductive_biases: ""      # Spatial, temporal, combinatorial, physics constraints
  ideal_training_data: ""       # Physics, parameters, acceptable vs misleading simplifications
  approach_summary: ""          # 2-3 sentence summary of model class and key choices

# ---------- Implementation Analysis ----------
# Populated by setup-problem Phase 0.6 when a benchmark section exists.
# Consumed by /design-model to make framework integration decisions.
# Leave empty {} if no benchmark.
implementation_analysis:
  frameworks_used: []              # Frameworks identified in paper's code
  implementation_complexity: ""    # SIMPLE, FRAMEWORK-HEAVY, CUSTOM-HEAVY
  framework_notes: ""              # How the paper's code works
  adaptation_strategy: ""          # direct_adapt, wrap_framework, reimplement, stop
  key_files_in_repo: []            # Notable files in paper's repo

# ---------- Model ----------
model:
  file: "problem/model.py"
  smoke_test_command: "python problem/model.py --num_epochs 1 --batch_size 4"
  architecture_notes: |
    Brief description of model architecture.
    Can be multi-line. Used in CLAUDE.md Architecture Summary section.
  loss_components:
    - { name: "<loss_name>", weight_name: "<lambda_xxx>", purpose: "<what it optimizes>" }
    # Add more as needed

# ---------- Critical Files ----------
# These appear in the CLAUDE.md critical files table.
# Framework scripts (collect_results, generate_slurm) are auto-added.
critical_files:
  - { file: "problem/model.py",            purpose: "Model + training",              when: "Most experiments" }
  - { file: "experiments-plan.json",        purpose: "Experiment tracking",           when: "Update passes and status" }
  - { file: "progress.txt",                purpose: "Session logs",                   when: "Every session" }
  - { file: "results/EXP-XXX_JOBID.json",  purpose: "Collected training results",    when: "Read -> analyze -> decide" }

# ---------- Milestones ----------
# Success criteria for the project. Each milestone groups related metrics.
milestones:
  - id: "MS-001"
    title: "<Primary Quality Milestone>"
    metrics:
      - { metric: "<metric_name>", threshold: "<operator><value>", required: true }
      # e.g., { metric: "f1", threshold: ">0.70", required: true }
  - id: "MS-002"
    title: "Generalization"
    metrics:
      - { metric: "overfit_ratio", threshold: "<3.0", required: true }

# ---------- Experiments ----------
# The experiment campaign. Status starts as "approved" for auto-run.
experiments:
  - id: "EXP-001"
    title: "Baseline Training"
    description: "Train with default hyperparameters. Establish baseline metrics."
    priority: 1
    milestone: "MS-001"
    dependencies: []
    acceptance_criteria:
      - "Model trains without errors for configured epochs"
      - "All metrics are computed and logged"
      - "Results JSON is generated with complete epoch history"
    config: { batch_size: 32, num_epochs: 40, learning_rate: 0.0001 }
  # Add more experiments...

# ---------- Log Format ----------
# How collect_results.py parses SLURM training logs.
# The default format works with all framework templates.
log_format:
  epoch_pattern: 'Epoch\s+(\d+)(?:\s+\[[^\]]+\])?\s*:\s*$'
  best_model_pattern: 'Saved best model:\s*(\S+),\s*val_loss:\s*([\d.]+)'
  metrics:
    - name: "train_loss"
      pattern: 'Train Loss:\s*{{N}}\s*\(MSE:\s*{{N}}\)'
      fields: ["train_loss", "train_mse"]
    - name: "val_loss"
      pattern: 'Val Loss:\s*{{N}}\s*\(MSE:\s*{{N}}\)'
      fields: ["val_loss", "val_mse"]
    - name: "task_metrics"
      pattern: '\[TASK\]\s*Precision:\s*{{N}},\s*Recall:\s*{{N}},\s*F1:\s*{{N}},\s*RMSE:\s*{{N}}'
      fields: ["precision", "recall", "f1", "matched_rmse"]
    - name: "lr_grad"
      pattern: 'LR:\s*{{N}},\s*GradNorm:\s*{{N}}'
      fields: ["lr", "grad_norm"]

# ---------- Hyperparameter Bounds ----------
# Agent can adjust within these ranges without researcher approval.
hyperparameter_bounds:
  learning_rate: { min: 1.0e-6, max: 1.0e-3, step: "10x" }
  batch_size:    { min: 4,      max: 64,      step: "2x" }
  dropout:       { min: 0.0,    max: 0.5,     step: 0.05 }
  grad_clip_norm: { min: 0.5,   max: 5.0,     step: 0.5 }
  num_epochs:    { min: 10,     max: 80,      step: 10 }
  weight_decay:  { min: 0,      max: 0.1,     step: "10x" }

# ---------- SLURM Configuration ----------
# Partition, QoS and GPU names are site-specific: use your own cluster's values.
slurm:
  partition: "<partition>"          # Partition name on your cluster. "" = cluster default; "local" = no SLURM
  qos: ""                           # SLURM QoS, only if your cluster requires one ("" = omit)
  gpu_type: "<gpu_type>"            # GPU type string accepted by your cluster's -G option ("" = any GPU)
  gpu_count: 1                      # Number of GPUs
  short_partition: ""               # Optional: used when partition is "" and time_limit < short_partition_max_hours
  long_partition: ""                # Optional: used when partition is "" and time_limit >= short_partition_max_hours
  short_partition_max_hours: 4      # Optional threshold (hours) for the two keys above
  gpu_constraint: ""                # Optional constraint passed to -C (e.g., a GPU memory variant)
  time_limit: "0-12:00:00"          # Wall time in d-hh:mm:ss format
  mem: "32G"                        # Memory allocation
  cores: 8                          # CPU cores
  output_base: "logs"               # Directory for SLURM output logs (repo-relative)
  env_setup: |                      # Shell commands injected into SBATCH script (required with --export=NONE)
    # commands that activate your Python environment on a compute node, e.g.:
    source activate <project_env_name>

# ---------- CLI Map ----------
# Maps hyperparameter names to CLI flags for SLURM script generation.
cli_map:
  batch_size: "--batch_size"
  num_epochs: "--num_epochs"
  learning_rate: "--learning_rate"

# ---------- Benchmark (optional) ----------
# Populated by /setup-problem when validating against published work.
# Leave as {} if not validating against a published paper.
# The /design-model skill reads this to generate the reproduce chain.
benchmark: {}
  # paper_title: ""                   # Full paper title
  # paper_authors: ""                 # "First Author et al."
  # paper_url: ""                     # DOI or URL
  # paper_year: null                  # Publication year (integer)
  # baseline_method: ""               # Architecture/method name, e.g., "3D U-Net with Dice+BCE loss"
  # baseline_metrics: {}              # metric_name: value, e.g., dice: 0.847, f1: 0.78
  # reproduction_tolerance:
  #   mode: "relative"                # "relative" (fraction) or "absolute" (raw difference)
  #   value: 0.05                     # 5% relative or 0.02 absolute
  # data_splits:
  #   description: ""                 # How the paper splits data (e.g., "5-fold cross-validation")
  #   train_fraction: null
  #   val_fraction: null
  #   test_fraction: null
  # num_seeds: 5                      # Number of random seeds for significance test
  # significance_threshold: 0.05      # p-value threshold for statistical claim

# ---------- Domain Notes ----------
# Free-form notes about the domain. Appears in CLAUDE.md for agent context.
domain_notes: ""

# ---------- Known Issues ----------
known_issues: []
```

## Available Problem Types

| Type | Template | Default Metrics | Best For |
|------|----------|----------------|----------|
| segmentation | segmentation.py | f1 >0.70, recall >0.80, overfit <3.0 | Pixel-level labeling (cells, tissue) |
| detection | detection.py | f1 >0.70, recall >0.80, overfit <3.0 | Object finding (particles, cells) |
| classification | classification.py | f1 >0.80, overfit <3.0 | Category prediction (phenotype, state) |
| regression | regression.py | rmse <0.10, overfit <3.0 | Continuous values (concentration, size) |
| tracking | detection.py* | f1 >0.70, recall >0.80, overfit <3.0 | Temporal object linking (*uses detection template) |
| custom | detection.py* | user-defined | Anything else (*needs manual template editing) |

## Metric Names Recognized by the Assembly Pipeline

The assembler maps these metric names to JSON paths in results files:

| Metric Name | JSON Path | Description |
|-------------|-----------|-------------|
| f1 | best_epoch.f1 | Detection/classification F1 |
| recall | best_epoch.recall | Detection completeness |
| precision | best_epoch.precision | Detection precision |
| overfit_ratio | final_epoch.overfit_ratio | Train/val loss ratio |
| matched_rmse | best_epoch.matched_rmse | Localization accuracy (pixels) |
| matched_rmse_nm | best_epoch.matched_rmse_nm | Localization accuracy (nm) |
| accuracy | best_epoch.accuracy | Classification accuracy |
| iou | best_epoch.iou | Segmentation intersection-over-union |
| dice | best_epoch.dice | Segmentation Dice coefficient |
| mse | best_epoch.mse | Mean squared error |
| rmse | best_epoch.rmse | Root mean squared error |
| r2 | best_epoch.r2 | R-squared coefficient |
| map | best_epoch.map | Mean average precision |

## Default Experiment Templates

These are the generic experiments that `setup_project.py` creates. The setup-problem skill should customize these based on the domain, but they serve as a starting skeleton:

1. **EXP-001 — Baseline Training** (priority 1, no deps): Train with defaults, establish baseline
2. **EXP-002 — Learning Rate Sweep** (priority 2, deps: EXP-001): Evaluate LR from 1e-5 to 1e-3
3. **EXP-003 — Regularization** (priority 3, deps: EXP-001): Add dropout, target overfit <3.0
4. **EXP-004 — Final Evaluation** (priority 4, deps: EXP-002, EXP-003): Test set metrics + comparison
