---
name: setup-problem
description: >
  Onboard a new research problem into the autonomous ML pipeline. Takes a researcher's
  free-form problem description (conversation, paper excerpt, or file) and produces a
  complete, pipeline-ready configuration: problem_definition.yaml, CLAUDE.md, and
  experiments-plan.json. Use this skill whenever the user describes a new scientific or ML
  problem they want to work on, mentions "set up a project", "configure the pipeline",
  "new problem", "onboard this experiment", provides a research description to turn into
  a pipeline config, or asks how to get started with a new research question. Also trigger
  when problem/problem_definition.yaml is empty or contains only placeholder values, or
  when CLAUDE.md has unfilled "*(Fill from problem_definition.yaml)*" placeholders.
---

# Setup Problem — Research Onboarding Skill

You are translating a researcher's mental model into structured pipeline configuration. The researcher thinks in terms of biology, physics, images, and scientific questions. Your job is to bridge that into the framework's YAML schema, experiment plans, and protocol files — without losing domain nuance.

The framework already has assembly scripts that generate CLAUDE.md and experiments-plan.json from a filled YAML. Your core task is filling the YAML intelligently from natural language, then running the assembly.

## Phase 0 — Gather the Problem Description

Before extracting anything, make sure you have enough information. The researcher may provide their problem in many forms:

- **Conversation**: "I want to track fluorescent nanoparticles in 3D confocal stacks..."
- **File**: A paper abstract, grant paragraph, or notes file
- **Partial YAML**: They may have started filling problem_definition.yaml

**Read the current state:**
```
Read problem/problem_definition.yaml
Read CLAUDE.md (check for unfilled placeholders)
```

**If the user hasn't described their problem yet**, ask them. Frame it as a conversation, not a form:

> "Tell me about your research problem. What are you trying to measure or predict?
> What does your data look like (images, time series, point clouds)?
> What would 'success' mean for this model?"

Don't ask all questions at once — start with the big picture, then drill into gaps after the first response. Most researchers will naturally cover 60-70% of what you need in their initial description.

## Phase 0.5 — Deep Problem Analysis

**Before extracting any structured fields**, you MUST produce a written analysis of the problem and present it to the researcher. This is the single most important step — it forces genuine understanding and creates an alignment checkpoint.

Write and present the following analysis:

```markdown
### Problem Analysis

1. **What is being measured/detected?**
   - Physical objects, their properties, their scale
   - What makes them detectable (contrast mechanism, signal type)

2. **What makes this problem hard?**
   - Why can't a simple baseline solve it?
   - What domain-specific challenges exist?

3. **What are the key inductive biases the model needs?**
   - Spatial: what spatial structure matters? (local features, global context, multi-scale)
   - Temporal: does time matter? If so, how? (ordering, causality, memory, variable length)
   - Combinatorial: is the output a fixed grid, a variable-length set, a graph, a sequence?
   - Physics: what physical constraints should the model respect?

4. **What data would an ideal training set contain?**
   - What physics generates the data?
   - What are the critical parameters (noise, density, dynamics)?
   - What simplifications would still produce useful training data?
   - What simplifications would make the data misleading?

5. **Candidate approach directions** (2-3 sentences)
   - General model class and output representation that could address this problem
   - This is advisory context for /design-model, not a prescription
```

**Critical rule**: You MUST present this analysis and ask "Does this match your understanding?" before proceeding to Phase 1. If the researcher corrects anything, update the analysis and re-present it. Only proceed after explicit confirmation.

This addresses three failure modes:
- Forces thinking before acting (can't skip to templates)
- Makes understanding explicit and verifiable (human sees the analysis)
- Creates an alignment checkpoint (human can correct misunderstandings)

If the human skips the checkpoint (e.g., "just proceed" without reviewing), note this in the summary and fall back to best-effort extraction.

## Phase 0.6 — Paper Implementation Analysis (benchmark only)

**Skip this phase if the benchmark section is empty or not populated.**

When a benchmark section exists (paper provided by the user or selected via `/find-benchmark`), analyze HOW the paper implemented their method before extracting structured fields. This analysis is consumed by `/design-model` to make informed decisions about framework integration.

**Step 1: Read the paper's code repository**

If `benchmark.code_url` is populated:
1. Fetch the repo's README and main training script
2. List the key source files (model definition, training loop, evaluation)
3. Identify import statements to determine frameworks used

If `benchmark.code_url` is empty: skip to Step 3 (classification will be based on paper description only).

**Step 2: Identify frameworks and their roles**

For each framework imported in the paper's code, classify its role:

| Framework Role | Examples | Impact |
|---------------|----------|--------|
| **Owns training loop** | Detectron2 (DefaultTrainer), MMDetection (Runner), MONAI (SupervisedTrainer), ultralytics | `wrap_framework` — model.py must use this framework's API |
| **Provides model components** | timm, segmentation_models_pytorch, torchvision.models | `direct_adapt` — import model class, write own training loop |
| **Evaluation only** | pycocotools, torchmetrics | Note as dependency, doesn't affect model structure |
| **Data loading only** | albumentations, kornia | Note as dependency, doesn't affect model structure |

**Step 3: Classify adaptation strategy**

| Signal | Strategy | Definition |
|--------|----------|------------|
| Code uses only `torch`, `torchvision`, `numpy`, standard libs | `direct_adapt` | Rewrite into single-file convention, preserving architecture |
| Code imports a framework that **owns the training loop** | `wrap_framework` | model.py imports the framework and uses its API. Do NOT reimplement. |
| Code imports a framework only for **model definitions** | `direct_adapt` | Import model class, write own training loop |
| No code + FULL architecture disclosure | `reimplement` | Implement from description using standard libraries |
| No code + PARTIAL/MINIMAL disclosure | `stop` | Cannot reproduce faithfully. Escalate to user. |
| Code has custom CUDA kernels | `wrap_framework` + note | Document custom components |

**Key distinction**: A framework that **owns the training loop** is `wrap_framework`. A framework that **provides model components** is `direct_adapt`.

**Step 4: Write implementation_analysis to YAML**

Add the following section to `problem_definition.yaml`:

```yaml
implementation_analysis:
  frameworks_used: ["detectron2", "pycocotools"]     # List all identified frameworks
  implementation_complexity: "FRAMEWORK-HEAVY"        # SIMPLE, FRAMEWORK-HEAVY, or CUSTOM-HEAVY
  framework_notes: |
    Paper uses Detectron2 with Mask R-CNN configured via YAML.
    Training via DefaultTrainer. Evaluation via custom COCOEvaluator
    with maxDets=2000. Data registered via DatasetCatalog.
  adaptation_strategy: "wrap_framework"               # direct_adapt, wrap_framework, reimplement, or stop
  key_files_in_repo:                                  # Optional: notable files in the paper's repo
    - path: "tools/train_net.py"
      purpose: "Training entrypoint"
    - path: "configs/mask_rcnn_R_50_FPN.yaml"
      purpose: "Model configuration"
```

**Step 5: Present in Phase 2 summary**

Include an "Implementation Assessment" block in the Phase 2 summary:
```
Implementation Assessment:
  Frameworks: [list]
  Complexity: [SIMPLE / FRAMEWORK-HEAVY / CUSTOM-HEAVY]
  Strategy: [direct_adapt / wrap_framework / reimplement / stop]
  Notes: [1-2 sentence summary of how the paper's code works]
```

## Phase 1 — Extract Structured Information

Derive all structured fields FROM the approved Problem Analysis (Phase 0.5), not directly from the raw description. The analysis is your grounded understanding — use it as the source of truth for everything below.

### Required Extractions

| Field | What to Look For | Example |
|-------|-----------------|---------|
| **project.name** | The project title — short, descriptive | "Nanoparticle 3D Tracking" |
| **project.description** | 1-2 sentence summary of the scientific goal | "Localize and track fluorescent nanoparticles in 3D confocal microscopy volumes" |
| **problem_type** | Map to: segmentation, detection, classification, regression, tracking, or custom | detection |
| **data.input_description** | What the raw data looks like | "3D confocal fluorescence stacks, 512x512x30 voxels" |
| **data.input_shape** | Tensor dimensions [N, C, ...] | [1, 1, 30, 512, 512] |
| **data.format** | HDF5, TIFF, PNG, NPY, custom | HDF5 |
| **model.architecture_notes** | Brief architecture sketch | "3D U-Net encoder → coordinate regression head" |
| **model.loss_components** | What losses to combine | [{name: "mse", weight_name: "lambda_mse", purpose: "localization accuracy"}] |

### Milestones (the "what does success look like?" answer)

Map the researcher's success criteria to structured milestones. Each milestone needs:
- An ID (MS-001, MS-002, ...)
- A title
- Metrics with thresholds (>, <, =) and whether they're required

**Common mappings from researcher language:**

| Researcher Says | Metric | Typical Threshold |
|----------------|--------|-------------------|
| "find most of the particles" | recall | >0.80 |
| "don't detect too many false positives" | precision | >0.70 |
| "good detection overall" | f1 | >0.70 |
| "accurate positions" | matched_rmse | depends on pixel size |
| "classify correctly" | accuracy or f1 | >0.80 |
| "predict the value" | rmse or r2 | problem-specific |
| "segment the regions" | dice or iou | >0.60 |
| "model shouldn't overfit" | overfit_ratio | <3.0 |

Always include an overfit_ratio milestone (MS for Generalization) — researchers rarely mention it explicitly but it's universally important.

### Experiments (informed by Problem Analysis)

Design 4-6 experiments that systematically address the challenges identified in the Problem Analysis (Phase 0.5):

1. **EXP-001** must always be a BASELINE — simplest viable model to establish a performance floor and verify the pipeline works.

2. Subsequent experiments should address the **specific challenges identified in the Problem Analysis**:
   - If temporal processing is critical → one experiment comparing temporal approaches
   - If output representation is non-obvious → one experiment comparing representations
   - If a specific loss design is important → one experiment testing loss variants
   - If data efficiency is a concern → one experiment on augmentation/regularization

3. The LAST experiment should always be a final evaluation combining best findings.

4. **DO NOT** generate generic experiments (e.g., "LR sweep") unless the Problem Analysis specifically identified learning rate as a likely bottleneck. Generic HP tuning is the autoloop's job, not the experiment plan's job.

Each experiment needs: id, title, description, priority, milestone, dependencies, acceptance_criteria, and optionally config overrides.

Present the experiment plan with rationale for each experiment tied back to the Problem Analysis.

### Data Preprocessing — Size and Format Gaps

Before configuring the model, check whether the raw data can be fed directly into the network. Large images, unusual formats, or multi-file datasets often need a preprocessing step.

**Size check — compare raw image dimensions to what the model can handle:**

| Raw Image Size | Action | Config Impact |
|---------------|--------|---------------|
| ≤256 on all dims | Feed directly | Set `data.input_shape` to raw size |
| 257–512 | Resize or light crop | Note resize in `architecture_notes` |
| >512 on any dim | **Patch/tile required** | See below |

**When patching is needed** (common for segmentation and detection on large microscopy images):

1. Add a `preprocessing` note in `architecture_notes` describing the patching strategy:
   - Patch size (typically 256x256 or 512x512)
   - Overlap for inference (typically 25-50% of patch size)
   - How patches are sampled during training (random crops vs grid)

2. Set `data.input_shape` to the **patch size** the model will actually see, not the raw image size. For example, 1024x1024 TIFF images with 256x256 patches → `input_shape: [1, 1, 256, 256]`.

3. Adjust batch_size — patches are smaller so you can fit more per batch. For 256x256 patches, batch_size 8-16 is typical.

4. Add a note in the **summary** (Phase 2) that patching is being applied:
   > "Raw images are 1024x1024 — too large for direct training. Will use 256x256 random crops during training and sliding-window with overlap during inference."

5. After copying the model template (Phase 3 Step 2), verify the Dataset class supports patch extraction from full images. If it only loads full images at a fixed size, note that it needs a `RandomCrop` or `PatchExtractor` added.

**Format check — does the template's dataset loader support the researcher's format?**

| Researcher's Format | Template Default | Action Needed |
|-------------------|-----------------|---------------|
| HDF5 | HDF5 | None |
| TIFF folder | HDF5 | Note: Dataset class needs TIFF loading (PIL/tifffile) |
| PNG/JPG folder | HDF5 | Note: Dataset class needs image folder loading |
| NPY files | HDF5 | Note: Dataset class needs numpy loading |

Flag format mismatches in the summary so the researcher knows the Dataset class needs adaptation.

### Training Time Budget — How Long Per Experiment?

During setup, estimate a sensible time budget range for the autoloop based on problem complexity. This sets the `TIME_BUDGET_SECONDS`, `TIME_BUDGET_MIN`, and `TIME_BUDGET_MAX` placeholders in the autoloop template.

**Estimation heuristics** (use the first matching rule):

| Factor | Default (s) | Min (s) | Max (s) | Reasoning |
|--------|------------|---------|---------|-----------|
| **Small model + small data** (<1K samples, <5 conv layers) | 120 | 60 | 300 | Fast convergence, quick iterations |
| **Medium model + medium data** (1K–50K samples, standard CNN/transformer) | 300 | 120 | 600 | Balanced iteration speed vs convergence |
| **Large model or large data** (>50K samples, deep architecture, 3D data) | 600 | 300 | 1200 | Needs time to see meaningful learning |
| **CPU-only training** | 300 | 120 | 600 | CPU is slow — cap to prevent stalls |
| **Multi-GPU / HPC** | 300 | 120 | 900 | Fast hardware, can afford longer runs |

**Adjustment factors** (multiply the default):
- 3D volumetric data: 2x (more compute per sample)
- Sequence/temporal data with >10 timesteps: 1.5x
- Very high resolution (>512px): 1.5x
- Simple regression/classification: 0.5x

**Example**: A 3D confocal segmentation problem with 5K samples on local GPU → base=300, factor=2x for 3D → default=600, min=300, max=1200.

Present the estimated budget in Phase 2 summary:
```
Time Budget: [default]s per experiment (range: [min]s–[max]s, agent-adjustable)
  Based on: [reasoning — e.g., "medium model + 3D volumetric data"]
```

The researcher can override this. If they say "my experiments take 20 minutes to converge," adjust accordingly.

### Compute Environment — Where Will Training Run?

Ask the researcher (or infer from context) where training will execute. This determines the SLURM config and the workflow the agent follows.

**Decision prompt**: "Where will you train — an HPC cluster with SLURM, a local GPU workstation, or CPU only?"

| Researcher Says | Compute Mode | Config Impact |
|----------------|-------------|---------------|
| "HPC", "cluster", "SLURM", "sbatch", "A100/V100/H100" | **slurm** | Full SLURM config (partition, GPU type, time limit, mem). Direct submission: Claude Code submits jobs via sbatch, polls for completion, collects results. |
| "local GPU", "my workstation", "RTX", "no SLURM" | **local_gpu** | Set `slurm.partition: "local"`. Single-session workflow: train directly with `python problem/model.py`. Agent runs training in-process. |
| "CPU", "laptop", "no GPU" | **cpu** | Set `slurm.partition: "local"`, `slurm.gpu_count: 0`. Limit batch_size and num_epochs. Note: training will be slow — recommend small models and fewer epochs. |

**Config changes per mode:**

For **slurm** mode:
- Fill `slurm` section: gpu_type, gpu_count, time_limit, mem, cores
- Set `slurm.qos` only if the cluster requires one (ask the researcher; leave `""` otherwise)
- Set `slurm.env_setup` with the shell commands that activate the project's Python environment on a compute node
- Set `slurm.partition` to the cluster's partition name (ask the researcher; do not assume one). Leave `""` to use the cluster's default partition
- If the cluster distinguishes GPU variants (e.g., by memory size), set `slurm.gpu_constraint` to the cluster's constraint name
- The agent generates SLURM scripts via `scripts/generate_slurm_script.py`
- Claude Code submits jobs directly via sbatch and collects results after completion
- Partition, QoS and GPU names are site-specific: take them from the researcher or the cluster's documentation

For **local_gpu** mode:
- Set `slurm.partition: "local"` and `slurm.gpu_type: "local"`
- Agent runs training directly: `python problem/model.py --num_epochs N --batch_size B`
- No SLURM scripts generated — training and analysis happen in a single session
- Add to `domain_notes`: "Training runs locally on GPU. No SLURM. Agent executes training directly and analyzes results in the same session."

For **cpu** mode:
- Same as local_gpu but add `slurm.gpu_count: 0`
- Tighten hyperparameter bounds: `num_epochs.max: 20`, `batch_size.max: 16`
- Add to `domain_notes`: "CPU-only training. Keep models small and epochs low. Smoke tests with --num_epochs 1 --batch_size 2."

If the researcher doesn't mention compute, **ask** — this directly affects how the agent operates.

### Simulation Compute (External MD Engines Only)

If `simulation_type` is `hoomd_md`, `oxdna`, or another external MD engine, also ask:
"Will simulations run locally or on SLURM too?"

For v1: only **local** simulation is supported. If the user says SLURM, note it in YAML (`simulation_compute: "slurm"`) but inform them: "SLURM simulation support is planned for v2. For now, simulations run locally. Training can still use SLURM."

Set `data_generation.simulation_compute` accordingly:
- `"local"` (default): simulations run via `python problem/simulate_data.py`
- `"slurm"` (placeholder for v2): noted in config, not yet implemented

### Data Generation — Real vs Simulated Data Decision

This decision matters because `data_generation` controls whether the `/generate-data` skill tries to create synthetic training data. Getting it wrong wastes time or blocks the pipeline.

**Decision rule — ask one question: "Does the researcher already have labeled training data?"**

- **YES** (they mention existing files, labeled images, HDF5 datasets, annotated data, "I have N samples"): Set `data_generation: {}` — an empty dict, nothing else. The researcher's real data is the training source. Do NOT populate simulation parameters just because you can imagine what a simulation might look like. This is important: even if you could theoretically simulate the data, if the researcher has real data, leave it empty.

- **NO** (they describe needing simulation, mention ground truth is hard to get, want synthetic data, or describe physics to simulate): Fill `data_generation` with simulation parameters. Read the reference for the expected schema:
  ```
  Read .claude/skills/setup-problem/references/problem-definition-schema.md
  ```

  **Select `simulation_type` based on the Problem Analysis:**

  | Domain Match | simulation_type | Action |
  |---|---|---|
  | Standard tracking/detection with Brownian particles | `brownian_tracking` | Use bundled simulation. Fill tracking-specific fields. |
  | Multi-modal particle classification | `multi_modal_classification` | Use bundled simulation. Fill classification-specific fields. |
  | **Physics don't match any bundled type** | `custom` | Set `simulation_type: "custom"` and populate `physics_description` from the Problem Analysis (section 4: "What data would an ideal training set contain?"). The `/generate-data` skill will use this to design simulation code from scratch. |
  | Molecular dynamics, Lennard-Jones, coarse-grained, colloids, polymer, self-assembly | `hoomd_md` (SUGGEST) | **Do NOT auto-select.** Ask the researcher: "Your problem sounds like it needs HOOMD-blue for simulation. This requires installing `hoomd` and `gsd`. Should I set this up?" If confirmed, fill HOOMD-specific fields (see schema). If declined, fall back to `custom`. |
  | DNA/RNA nanotechnology, DNA origami, nucleotide simulation, base pairing, hybridization | `oxdna` (SUGGEST) | **Do NOT auto-select.** Ask the researcher: "Your problem involves DNA/RNA simulation. I'd recommend oxDNA. This requires `oxpy` (built from source). Should I set this up?" If confirmed, fill oxDNA-specific fields (see schema). If declined, fall back to `custom`. |

  **Fallback mapping** (if Problem Analysis doesn't clearly indicate):

  | problem_type | simulation_type | Key fields to populate |
  |---|---|---|
  | tracking, detection | `brownian_tracking` | num_trajectories, frames_per_trajectory, max_particles, fov_pixels, pixel_size, diffusion_coeff, etc. |
  | classification | `multi_modal_classification` | num_samples, crop_size, scattering_frames, fluorescence_frames, particle_classes, etc. |
  | segmentation | `brownian_tracking` (render full FOV) | Same as tracking but larger fov_pixels |
  | regression | Choose based on domain | Depends on what's being predicted |
  | Any + MD/particle simulation keywords | `hoomd_md` (suggest, confirm with user) | See `hoomd_md` schema in problem-definition-schema.md |
  | Any + DNA/RNA simulation keywords | `oxdna` (suggest, confirm with user) | See `oxdna` schema in problem-definition-schema.md |
  | custom / unrecognized | `custom` | Must populate `physics_description` |

  **For `multi_modal_classification`**, extract particle classes from the researcher's description:
  - Each class needs: `name`, `material` (polystyrene/gold/protein/custom), `diameter_nm`, `fluorescent` (true/false)
  - Set imaging parameters from the researcher's setup: `pixel_size_nm`, `na`, `wavelength_nm`, frame rates
  - The simulation handles physics-based signal generation (iSCAT contrast, fluorescence intensity, Brownian diffusion)

  Always include `simulation_type` explicitly — this is what `/generate-data` uses to select the correct simulation backend.

- **UNCLEAR**: Leave `data_generation: {}` and note in the summary: "Data generation left empty — use `/generate-data` if you need synthetic training data later." It's better to leave it empty and let the researcher add it than to fill it incorrectly.

### Model Compatibility Check for MD Data

When `simulation_type` is `hoomd_md`, `oxdna`, or `custom` with coordinate-based output (not rendered images):

The model's Dataset class must be able to load the **coordinates HDF5 format** (`/coordinates [N, T, M, D]` instead of `/images [N, T, H, W]`). This is a different data shape than the standard templates expect.

**Actions during setup:**
1. If using a framework template (detection, classification, etc.) → note in `architecture_notes` that the Dataset class needs modification to load coordinates instead of images.
2. If writing `model.py` from scratch → include a `CoordinatesDataset` class that loads `/coordinates`, `/types`, and optionally `/labels` from HDF5.
3. Add a warning in the Phase 2 summary:
   > "NOTE: This problem uses coordinate data from [HOOMD-blue / oxDNA], not rendered images. The model's Dataset class must load HDF5 `/coordinates [N,T,M,D]` format instead of `/images`."
4. Set `output_mode: "coordinates"` in the `data_generation` YAML (or `"images"` if the model does need rendered images from particle positions).

## Phase 2 — Present and Confirm

Before writing any files, present your extraction to the researcher as a readable summary. This is a critical checkpoint — wrong assumptions here propagate everywhere.

Format it as:

```
Problem Setup Summary
=====================

Project: [name]
Type: [problem_type]
Goal: [description]

Data:
  Input: [input_description]
  Raw size: [raw image dimensions]
  Model input shape: [input_shape] (after any patching/resize)
  Format: [format]
  Preprocessing: [none / resize to NxN / patch into NxN with M overlap / etc.]

Architecture: [architecture_notes]

Compute: [slurm / local_gpu / cpu]
  [If slurm: partition, GPU type, time limit]
  [If local_gpu: "Training runs directly, no SLURM"]
  [If cpu: "CPU only — small models, limited epochs"]

Time Budget: [default]s per experiment (range: [min]s–[max]s, agent-adjustable)
  Based on: [reasoning]

Implementation Assessment (if benchmark):
  Frameworks: [list]
  Strategy: [adaptation_strategy]
  Notes: [brief summary]

Milestones:
  MS-001: [title] — [metric] [threshold] (required: yes/no)
  MS-002: [title] — [metric] [threshold] (required: yes/no)

Experiments:
  EXP-001: [title] — [1-line description]
  EXP-002: [title] — [1-line description] (depends: EXP-001)
  ...

Assumptions I made:
  - [list anything you inferred rather than heard explicitly]

Does this look right? I can adjust any of these before generating the config files.
```

**Wait for confirmation.** If the researcher corrects anything, update your extraction and re-present. Only proceed to Phase 3 after explicit approval (even a simple "looks good" or "yes").

## Phase 3 — Generate Configuration Files

### Step 1: Write problem_definition.yaml

Use the full schema from the reference file. Fill every field — leave nothing as empty string or empty list if you have information for it.

```bash
# Back up existing file if it has content beyond the template
python -c "
import os
f = 'problem/problem_definition.yaml'
if os.path.exists(f):
    with open(f) as fh:
        content = fh.read()
    if 'name: \"\"' not in content:
        import shutil
        shutil.copy2(f, f + '.bak')
        print(f'Backed up to {f}.bak')
    else:
        print('Template file, no backup needed')
else:
    print('No existing file')
"
```

Write the YAML using the Edit or Write tool. Structure it exactly as the schema specifies — the assembly script depends on the field names and nesting.

**Persist the Problem Analysis** in the YAML's `problem_analysis` section. This ensures downstream skills (generate-data, autoloop) have access to the verified understanding:

```yaml
problem_analysis:
  what_is_measured: "..."       # From Phase 0.5 section 1
  what_makes_it_hard: "..."     # From Phase 0.5 section 2
  key_inductive_biases: "..."   # From Phase 0.5 section 3
  ideal_training_data: "..."    # From Phase 0.5 section 4
  approach_summary: "..."       # From Phase 0.5 section 5
```

If `simulation_type` is `"custom"`, also populate `data_generation.physics_description` from the Problem Analysis section 4 ("What data would an ideal training set contain?").

### Step 2: Reserved

Model architecture design has moved to the `/design-model` skill. This skill no longer writes `problem/model.py`. Proceed to Step 3.

### Step 3: Run the assembly pipeline

```bash
python framework/claude_protocol/assemble_claude_md.py \
  --problem problem/problem_definition.yaml \
  --output CLAUDE.md \
  --experiments_json experiments-plan.json
```

This generates both CLAUDE.md (with filled protocol sections) and experiments-plan.json (with structured experiment tracking).

### Step 4: Validate

Run the validation script to check everything was generated correctly:

```bash
python .claude/skills/setup-problem/scripts/validate_setup.py
```

Also run the existing experiment plan tests:
```bash
python -m pytest tests/test_experiment_plan.py -v
```

## Phase 4 — Report

Print a completion summary. Choose the appropriate variant:

**If benchmark section is populated:**

```
Setup Complete (understanding phase)
=====================================
| File                        | Status  | Details                          |
|-----------------------------|---------|----------------------------------|
| problem_definition.yaml     | DONE    | [problem_type], [N] milestones   |
| CLAUDE.md                   | DONE    | Protocol assembled, no blanks    |
| experiments-plan.json       | DONE    | [N] experiments, all "approved"  |

Next steps:
  1. Run /design-model to design the model (reproduction + improvements)
  2. Set up training data:
     - If data_generation was populated: run /generate-data to create HDF5 training data
     - If data_generation is empty (real data): set TRAIN_H5_PATH and VAL_H5_PATH env vars
```

**If NO benchmark:**

```
Setup Complete
==============
| File                        | Status | Details                          |
|-----------------------------|--------|----------------------------------|
| problem_definition.yaml     | DONE   | [problem_type], [N] milestones   |
| CLAUDE.md                   | DONE   | Protocol assembled, no blanks    |
| experiments-plan.json       | DONE   | [N] experiments, all "approved"  |
| tests/                      | PASS   | experiment plan schema valid     |

Next steps:
  1. Run /design-model to design the model architecture
  2. Set up training data:
     - If data_generation was populated: run /generate-data to create HDF5 training data
     - If data_generation is empty (real data): set TRAIN_H5_PATH and VAL_H5_PATH env vars
  3. Configure autonomous experimentation with /autoloop (after /design-model)
```

## Problem Type Selection Guide

When the researcher's problem doesn't map cleanly to one type, use this decision tree:

```
Is the output per-pixel labels?
  YES → segmentation
  NO ↓
Is the output bounding boxes or point locations?
  YES → detection
  NO ↓
Is the output a discrete category?
  YES → classification
  NO ↓
Is the output a continuous value?
  YES → regression
  NO ↓
Is it temporal (tracking objects across frames)?
  YES → detection (closest match, note "tracking" in architecture_notes)
  NO → custom (will need researcher input on template choice)
```

## Handling Ambiguity

If you're unsure about a field:
- **problem_type**: Ask — this drives template selection
- **metrics/thresholds**: Use conservative defaults from the type, note them as assumptions
- **architecture**: Suggest based on problem_type but mark as "suggested, please review"
- **experiments**: Use the defaults + 1-2 domain-specific ones; mark domain-specific as "proposed" status so the researcher must approve them before the agent runs them
- **data_generation**: Leave empty if unclear — the /generate-data skill handles this separately

The principle is: better to present a reasonable default and let the researcher correct it than to ask 20 questions before doing anything.

## Error Recovery

| Error | Cause | Fix |
|-------|-------|-----|
| `assemble_claude_md.py` fails with KeyError | Missing field in YAML | Check YAML against schema reference, add missing field |
| `No module named 'yaml'` | PyYAML not installed | `pip install pyyaml` (assembler has fallback parser, but YAML lib is preferred) |
| pytest fails on experiments-plan.json | Schema mismatch | Check that all experiments have required fields (id, title, priority, passes, status, dependencies) |
| Model design | N/A | Model writing moved to /design-model skill | Run /design-model after setup completes |
| CLAUDE.md still has placeholders | Assembly script didn't fill a section | Check that YAML has the corresponding field populated |
