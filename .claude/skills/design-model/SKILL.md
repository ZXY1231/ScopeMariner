---
name: design-model
description: >
  Design model architecture for any ML problem -- handles benchmark reproduction
  (framework learning + faithful implementation) and fresh problem design
  (problem-analysis-driven architecture). Can propose multiple models (baseline +
  improvements) linked to per-experiment model files. Use this skill whenever the
  user says "design model", "write model", "implement architecture", "reproduce
  method", "create the model", "implement the paper's method", or references
  /design-model. Also trigger when problem_definition.yaml has a populated
  benchmark section and no model files exist yet, or when the user wants to add
  improvement models after a baseline passes.
---

# Design Model -- Architecture Design Skill

You are designing model architecture for an ML problem. This skill handles two paths:

1. **Benchmark path**: Reproduce a published method faithfully. Learn the framework (if any), adapt or reimplement the architecture, then propose improvements.
2. **Fresh path**: Design architecture from scratch based on the Problem Analysis in `problem/problem_definition.yaml`.

Both paths produce model files in `problem/models/`, link them to experiments in `experiments-plan.json`, and install enforcement gates (benchmark only).

## When This Skill Runs

```
/find-benchmark (optional) -> /setup-problem -> /design-model -> /autoloop
                                                ^^^ YOU ARE HERE

Benchmark path:  Phase 0 -> 0.5 -> 0.6 -> 1A [env check -> learn -> write] -> 1B -> 2 -> 3 -> 4
Fresh path:      Phase 0 -> 1C -> 1B -> 2 -> 4
```

Model files are written to `problem/models/`:
- `model_baseline.py` -- the primary baseline model
- `model_improved_1.py`, `model_improved_2.py`, etc. -- optional improvements

## Phase 0 -- Context Detection & Path Selection

### Step 1: Read problem definition

```
Read problem/problem_definition.yaml
```

Check the `benchmark` section:
- If `benchmark` is populated (has `baseline_metrics`, `paper_title`, etc.) -> **BENCHMARK PATH**
- If `benchmark` is `{}` (empty) or missing -> **FRESH PATH**

### Step 2: Read existing model files

```bash
ls problem/models/*.py 2>/dev/null
ls problem/model.py 2>/dev/null
```

If model files already exist:
- Back them up: `cp problem/models/model_baseline.py problem/models/model_baseline.py.bak`
- Warn the user: "Existing model files found. Regenerating will overwrite them. Proceed?"
- Wait for confirmation.

### Step 3: Read problem context

Read `problem_analysis` and `implementation_analysis` from the YAML. These inform architecture decisions.

### Step 4: Idempotency check

```
Read experiments-plan.json
```

If experiments already have `model_file` fields:
- Warn: "Experiments already have model_file assignments. Regenerating will update them. Proceed?"
- Wait for confirmation.

---

## Phase 0.5 -- Metric Alignment Gate (benchmark only)

**Skip if no benchmark.**

Apply the metric alignment gate documented in `references/metric-alignment-gate.md`. This is a HARD BLOCK -- do not proceed to Phase 1 if the gate fails.

Summary of what the gate checks:
1. Classify benchmark metrics by semantic level (pixel / object / image)
2. Classify pipeline-available metrics by semantic level
3. Cross-level substitution check -- pixel metrics CANNOT substitute for object metrics
4. Evaluation protocol verification (post-processing, matching, thresholds)
5. If BLOCKED: present actionable guidance and STOP

The full decision tables, gap guidance, and common traps are in the reference document.

---

## Phase 0.6 -- Reproducibility Gate (benchmark only)

**Skip if no benchmark.**

After the Metric Alignment Gate passes, determine whether the paper provides enough information to reproduce its method.

### Step 1: Can we reproduce? (Reproducibility Gate)

Gather two pieces of information and make a go/no-go decision.

**Check A -- Code availability:**
1. Read `benchmark.code_url` from `problem/problem_definition.yaml`.
   - If populated: fetch the repo and locate the model definition file (look for `model.py`, `network.py`, `arch.py`, or similar in `src/`, `models/`, or root).
2. If `code_url` is empty but `paper_url` is populated: check the paper page for a linked GitHub repo (many papers link code in the abstract or "Code Availability" section).
3. Record: `code_found: true/false`, `model_file: <path or none>`.

**Check B -- Architecture disclosure level:**
Read `benchmark.baseline_method` and `problem_analysis`. Classify the disclosure:
- **FULL**: paper describes specific architecture, layer types, dimensions, loss functions, training details. Enough to implement without guessing. Examples: "ResNet-50 backbone with FPN neck, 256-dim features, focal loss alpha=0.25 gamma=2", "3D U-Net with Dice+BCE loss, 4 encoder blocks, 32-64-128-256 channels."
- **PARTIAL**: paper names the architecture family but omits key details. Examples: "Mask R-CNN", "U-Net with attention", "DenseNet variant."
- **MINIMAL**: paper only says "deep learning", "CNN-based", or provides no architectural information.

**Check C -- Multiple baselines:**
If the benchmark section describes multiple methods:
- List all methods with their reported metrics.
- Prefer the method with code available.
- If multiple have code, prefer the best-performing one.
- Document which method you are reproducing and why.

**Reproducibility Gate decision:**

| Code | Disclosure | Verdict |
|---|---|---|
| Found | Any level | **PROCEED** -- adapt original code |
| Not found | FULL | **PROCEED** -- implement from description |
| Not found | PARTIAL | **STOP** -- not enough to reproduce |
| Not found | MINIMAL | **STOP** -- not enough to reproduce |

**If STOP:**
```
Reproduction Not Possible
===========================
Paper: [paper_title]
Method: [baseline_method]
Code: not available
Architecture disclosure: [PARTIAL/MINIMAL] -- [what is missing]

This paper does not provide enough information to reproduce their method.
Without code or a full architecture description, any implementation would
be guesswork, not reproduction.

Options:
  1. Run /setup-problem without benchmark -- Claude designs a model for
     this task and compares against the paper's reported metrics
     (comparison, not reproduction)
  2. You provide the code or additional architecture details
  3. You find a different paper with better disclosure for this task
```

**Do NOT proceed to Phase 1 if STOP.** Wait for user's choice.

---

## Phase 1 -- Model Design

### Phase 1A -- Benchmark: Framework Learning + Reproduction Model

Read `implementation_analysis.adaptation_strategy` from the YAML to determine the approach.

#### When `wrap_framework`:

1. **Environment validation** (subagent-eligible):
   Run the install script to check if the framework is available:
   ```bash
   python .claude/skills/design-model/scripts/install_framework.py {framework_name}
   ```
   Parse the JSON output.

   **If `installed: true`** (method: `already_installed`):
   - Log: "Framework {name} {version} already installed."
   - Proceed to step 2.

   **If `installed: false`**:
   - Attempt installation:
     ```bash
     python .claude/skills/design-model/scripts/install_framework.py {framework_name} --install
     ```
   - **If now `installed: true`**: Log install method used. Proceed to step 2.
   - **If still `installed: false`**: Read the JSON `attempts` and `blockers`. Present to user:
     ```
     Framework Install Failed
     ========================
     Framework: {framework}
     Platform: {platform}
     Attempts:
       1. {method}: {error}
       2. {method}: {error}

     Blockers: {blockers}

     Options:
       1. Fix manually: install {blockers}, then re-run /design-model
       2. Switch strategy: change adaptation_strategy to "direct_adapt" or "reimplement"
          (Claude adapts the paper's code without the framework dependency)
       3. Abort: stop and investigate

     Recommendation: option 2 if blockers are platform-level (e.g., no MSVC on Windows)
     ```
     Wait for user's choice. If option 2: update `implementation_analysis.adaptation_strategy`
     in the YAML. Log `[AUTONOMY: STRATEGY-CHANGE -- wrap_framework -> {new}, reason: {framework}
     install failed on {platform}]`. Restart Phase 1A with the new strategy.

   **Subagent note:** If the install script fails and the error messages are complex
   (multiple compiler errors, version conflicts), consider dispatching a subagent to
   read the full error output, consult `references/framework-install-methods.md`,
   and attempt creative fixes before presenting the failure to the user.
   The subagent returns a simple verdict: `{ installed: bool, fix_applied: str | null }`.

2. **Learn the framework**:
   - Read the framework's documentation (use WebFetch/WebSearch)
   - Read the paper's training script and config files (use WebFetch on code_url)
   - Understand: how configs work, how training runs, how evaluation runs, what the outputs look like
3. Write a model file that **uses the framework's API** -- NOT a reimplementation
   - `import {framework}` is expected and correct
   - Adapt only: CLI args (`--num_epochs`, `--batch_size`, `--learning_rate`, `--time_budget`), `[TASK]` log line output, data path resolution via env vars
   - The framework handles training, evaluation, model building internally
4. Output: `problem/models/model_baseline.py`
5. Present design to user with reasoning

#### When `direct_adapt`:

1. Read the paper's code
2. Rewrite into single-file convention (Config dataclass, Dataset, Model, Loss, Training, Inference, `main()`)
3. Preserve architecture exactly -- change scaffolding, not the model
4. Output: `problem/models/model_baseline.py`

#### When `reimplement`:

1. Check standard libraries for the described architecture:
   ```python
   # Classification/general: timm (400+ models)
   python -c "import timm; print([m for m in timm.list_models() if 'KEYWORD' in m.lower()])"

   # Segmentation: segmentation_models_pytorch
   python -c "import segmentation_models_pytorch as smp; print(smp.encoders.get_encoder_names())"

   # Detection/instance seg: torchvision or detectron2
   python -c "import torchvision; print(dir(torchvision.models.detection))"
   ```
2. If found in a library -> import and wrap in framework conventions
3. If not in any library -> implement from the paper's description, borrowing code patterns from `framework/templates/`
4. Output: `problem/models/model_baseline.py`

#### After writing (all strategies):

Present the architecture decision to the user:

```
Architecture Design for Reproduction
======================================
Paper method: [baseline_method]
Source: [adapted from original code / implemented from description / library import]
Code: [url or "not available -- implemented from FULL description"]

[If adapted from code:]
Original code: [url/path]
Adaptations: [what was changed for framework compatibility]

[If from library:]
Library: [e.g., timm.create_model('vovnet99s', pretrained=True)]

[If gap exists:]
Gap: [what differs from the paper's exact method]
Reason: [why -- e.g., "original code uses custom CUDA kernel, replaced with PyTorch equivalent"]

The model follows framework conventions:
  - Single-file: Config, Dataset, Model, Loss, Training, Inference, main()
  - [TASK] log format compatible with collect_results.py
  - CLI args: --num_epochs, --batch_size, --learning_rate, --time_budget
  - HDF5 loading via TRAIN_H5_PATH / VAL_H5_PATH env vars
  - Synthetic data fallback for smoke testing

Approve?
```

Wait for user approval. Then run quality gates:
```bash
python -m py_compile problem/models/model_baseline.py
python problem/models/model_baseline.py --num_epochs 1 --batch_size 4
```

If quality gates fail, fix and retry (up to 2 attempts). If still failing, ask user.

---

### Phase 1B -- Improvement Models (both paths, optional)

After the baseline is designed:

1. Analyze limitations:
   - Benchmark path: post-publication advances, known weaknesses of the architecture
   - Fresh path: gaps identified in problem analysis
2. Propose 1-3 improvement models (separate files in `problem/models/`)
3. Present ALL models in a table:
   ```
   Model Design Proposals
   ======================
   | # | File | Architecture | Linked Experiment | Status |
   |---|------|-------------|-------------------|--------|
   | 1 | model_baseline.py | [arch] | EXP-BASELINE | approved |
   | 2 | model_improved_1.py | [arch] | EXP-IMPROVE-1 | proposed |
   | 3 | model_improved_2.py | [arch] | EXP-IMPROVE-2 | proposed |

   Approve all, select a subset, or modify? (Baseline only is fine -- improvements are optional.)
   ```
4. Wait for approval
5. If user rejects all improvements: proceed with baseline only. No re-proposal.
6. Write approved improvement model files.
7. Run quality gates on each improvement model:
   ```bash
   python -m py_compile problem/models/model_improved_N.py
   python problem/models/model_improved_N.py --num_epochs 1 --batch_size 4
   ```

---

### Phase 1C -- Fresh Path: Problem-Driven Baseline

When no benchmark exists, Claude designs the model from the Problem Analysis.

This is NOT template selection. Claude reads the Problem Analysis and reasons about what architecture fits the problem. Templates in `framework/templates/` are available as **reference for code patterns** (Config dataclass, training loop, log format), not as architecture prescriptions.

#### Design process:

1. **Re-read the approved Problem Analysis** (from `problem_analysis` in YAML), focusing on:
   - What spatial/temporal structure does the data have?
   - What makes this problem hard?
   - What inductive biases does the model need?

2. **Read templates** in `framework/templates/` as reference implementations:
   ```bash
   ls framework/templates/*.py
   ```
   Understand: Config dataclass pattern, HDF5 loading, training loop structure, `[TASK]` log format, CLI args, time budget support. Borrow these patterns. Do NOT copy a template wholesale based on problem_type.

3. **Reason about architecture** -- design a model that addresses the Problem Analysis:
   - What model class fits the identified inductive biases? (e.g., 3D data -> 3D convolutions; dense objects -> attention; multi-scale -> feature pyramid)
   - What loss function(s) address the identified challenges? (e.g., class imbalance -> focal loss; boundary precision -> dice + boundary loss)
   - What is the simplest architecture that could work? Start simple -- autoloop optimizes later.

4. **Present the architecture design** to the researcher with reasoning:
   ```
   Proposed Model Design
   =====================
   Architecture: [description]
   Reasoning: [why this fits the problem, tied to Problem Analysis]

   Loss: [components]
   Reasoning: [why these losses, tied to Problem Analysis challenges]

   Key design choices:
   - [Problem Analysis point] -> [design decision]
   - [Problem Analysis point] -> [design decision]

   Approve?
   ```

5. **Wait for user approval.** If the researcher corrects anything, revise and re-present.

6. **Write `problem/models/model_baseline.py`** following framework conventions:
   - Single-file structure: Config dataclass, Dataset, Model, Loss, Training, Inference, `main()`
   - Compatible with `collect_results.py` log format (`[TASK]` print lines)
   - Synthetic data fallback for smoke testing (generate small fake data if no HDF5 provided)
   - Support `--num_epochs`, `--batch_size`, `--learning_rate`, `--time_budget` CLI args
   - Support HDF5 data loading via `TRAIN_H5_PATH` / `VAL_H5_PATH` env vars

7. **After writing, adapt specifics to the domain:**
   - **Config defaults**: Update `image_size`, `num_channels`, `num_classes`, etc.
   - **Log format compatibility**: The `[TASK]` print line must match `log_format.metrics` in the YAML
   - **Dataset class**: Ensure the loader supports the researcher's data format

8. **Run quality gates:**
   ```bash
   python -m py_compile problem/models/model_baseline.py
   python problem/models/model_baseline.py --num_epochs 1 --batch_size 4
   ```

9. Then proceed to Phase 1B for optional improvements.

---

## Phase 2 -- Experiment Linkage

### Step 1: Read current experiments

```
Read experiments-plan.json
```

### Step 2: Link models to experiments

**For BENCHMARK PATH:**

1. `model_baseline.py` -> linked to `EXP-BASELINE` (status "approved", priority 1)
2. `model_improved_N.py` -> linked to `EXP-IMPROVE-N` (status "proposed", priority 11+N)
3. **Existing root experiments**: graft `EXP-BASELINE` as dependency:
   - For each existing experiment with `"dependencies": []` (excluding EXP-BASELINE itself):
     a. Add `"EXP-BASELINE"` to its `dependencies` array
     b. Append to its `acceptance_criteria`: `"Same evaluation protocol as EXP-BASELINE (data splits, metrics, seed)"`
     c. Log: `[AUTONOMY: GRAFT -- EXP-BASELINE added as dependency to [EXP-ID]]`
4. **Priority shift**: +10 to all non-chain experiments
5. Optional: create EXP-ABLATION (status "proposed", priority 61) and EXP-CLAIM (status "proposed", priority 62) per the claim-validation chain:
   - EXP-ABLATION: component ablation study, depends on EXP-BASELINE
   - EXP-CLAIM: multi-seed statistical claim validation, depends on EXP-BASELINE
   - Both have `"benchmark_chain": true, "optional": true`

**For FRESH PATH:**

1. `model_baseline.py` -> linked to EXP-001 (or existing baseline experiment)
2. `model_improved_N.py` -> linked to new `EXP-IMPROVE-N` experiments (status "proposed")
3. No dependency grafting or priority shifting needed

### Step 3: Set model_file on experiments

For each experiment linked to a model file, set the `model_file` field:
```json
{
  "id": "EXP-BASELINE",
  "model_file": "problem/models/model_baseline.py",
  ...
}
```

### Step 4: Update YAML

Update `model.file` in `problem/problem_definition.yaml` to point to the baseline:
```yaml
model:
  file: problem/models/model_baseline.py
```

### Step 5: Re-run assembly

```bash
python framework/claude_protocol/assemble_claude_md.py \
  --problem problem/problem_definition.yaml \
  --output CLAUDE.md \
  --experiments_json experiments-plan.json
```

### Step 6: Write updated experiments-plan.json

Verify: `python -m pytest tests/test_experiment_plan.py -v`

---

## Phase 3 -- Enforcement Installation (benchmark only)

**Skip if no benchmark.**

Three layers of enforcement ensure the reproduce-first workflow is maintained.

### Layer 1: Dependencies (automatic)

The dependency structure from Phase 2:
```
Core (approved -- autoloop picks this up):
  EXP-BASELINE (no deps)
      -> [existing root experiments] (grafted dependency)

Optional (proposed -- ignored until user approves):
  EXP-ABLATION (depends: EXP-BASELINE)
  EXP-CLAIM (depends: EXP-BASELINE)
```

The CLAUDE.md Task Selection Rules already enforce dependency ordering.
The `"status": "proposed"` on optional experiments means the agent will never pick them up
(per CLAUDE.md rule: "NEVER pick experiments with status proposed").

### Layer 2: CLAUDE.md Benchmark Validation Gate

Insert the following block into CLAUDE.md **after the Task Selection Rules section** (after "NEVER pick experiments with status proposed"):

```markdown
## Benchmark Validation Gate (conditional)

> **GATE CHECK**: Read `experiments-plan.json`. If an experiment with id `"EXP-BASELINE"` exists:
>
> 1. **Free exploration is BLOCKED** until EXP-BASELINE has `"passes": true`.
>    The autoloop DECIDE step 2b (Seed Ideas) MUST NOT activate while EXP-BASELINE is incomplete.
> 2. Once EXP-BASELINE passes, autoloop proceeds normally -- existing experiments
>    (now unblocked by the grafted dependency) run in priority order.
> 3. **Escape hatch**: If EXP-BASELINE has been attempted 3+ times and failed each time
>    (check `autonomy_log` for 3+ `"status": "failed"` entries), create `decision_needed.md`:
>    "Baseline reproduction failed 3 times. Published results may not be reproducible with this
>    pipeline. Human decision needed: adjust tolerance, change approach, or abandon benchmark."
>
> Optional experiments (EXP-ABLATION, EXP-CLAIM) have `"status": "proposed"` and are
> ignored by the agent until the user explicitly approves them.
>
> If NO experiment with id `"EXP-BASELINE"` exists in the plan, **ignore this section entirely**.
> Non-validation experiments are completely unaffected by this gate.
```

**How to insert**: Read CLAUDE.md, find the line "NEVER pick experiments with status proposed", and insert the gate block after that section (before the next `##` heading).

If autoloop.md already exists, also insert a reminder in the DECIDE step:
```
# Added by /design-model
# CHECK: If EXP-BASELINE exists in plan and passes==false, do NOT fall back to Seed Ideas.
# See "Benchmark Validation Gate" in CLAUDE.md.
```

### Layer 3: validate_claim.py reference

The script is at `.claude/skills/design-model/scripts/validate_claim.py`. It is referenced in EXP-CLAIM's acceptance criteria. The agent runs it as the final step of EXP-CLAIM -- only relevant if the user approves that experiment.

---

## Phase 4 -- Verify & Report

### Step 1: Run quality gates on all model files

```bash
python .claude/skills/design-model/scripts/validate_model.py
```

### Step 2: Run experiment plan tests

```bash
python -m pytest tests/test_experiment_plan.py -v
```

### Step 3: Print summary

```
Model Design Complete
=====================
| Model File | Architecture | Linked Experiment | Status |
|------------|-------------|-------------------|--------|
| model_baseline.py | [arch] | EXP-BASELINE | approved |
| model_improved_1.py | [arch] | EXP-IMPROVE-1 | proposed |

[If benchmark:]
Enforcement:
  Layer 1: Hard dependencies in experiments-plan.json
  Layer 2: CLAUDE.md gate blocks exploration until EXP-BASELINE passes
  Layer 3: validate_claim.py available for EXP-CLAIM

Default model: problem/models/model_baseline.py (set in YAML model.file)

Next steps:
  1. Run /autoloop to begin experimentation
  2. Autoloop starts with EXP-BASELINE using model_baseline.py
  3. After baseline passes, approve improvement experiments
```

---

## Error Recovery

| Problem | Solution |
|---------|----------|
| `model_baseline.py` does not compile | Read the traceback, fix the syntax error, re-run `py_compile`. If Claude-generated code, check for import issues or missing f-string closures. |
| Smoke test fails (exit code != 0) | Check stderr for the error. Common causes: missing imports, wrong tensor shapes, incompatible data format. Fix and re-run. |
| Smoke test times out (>60s) | Model may be too large for batch_size=2. Reduce model capacity or check for infinite loops. |
| Framework import fails | Phase 1A step 1 handles this automatically. If you reach this error outside Phase 1A (e.g., during smoke test after a system update), re-run: `python .claude/skills/design-model/scripts/install_framework.py {framework} --install`. If that fails, present fallback options to user (see Phase 1A step 1). |
| Metric alignment gate BLOCKED | Pipeline evaluates at the wrong semantic level. See `references/metric-alignment-gate.md` for specific guidance per gap type. Do NOT proceed until fixed. |
| Reproducibility gate STOP | Paper lacks code and full architecture disclosure. Present the three options to the user (fresh design, provide code, find another paper). |
| `experiments-plan.json` test fails | Check for duplicate IDs, circular dependencies, or missing required fields. Common after dependency grafting -- ensure no experiment depends on itself. |
| Quality gates pass locally but fail on HPC | Check for CUDA/GPU-specific code paths. Ensure synthetic data fallback works without GPU. |
| User rejects architecture design | Revise based on feedback. Ask what specifically they want changed. Do not re-propose rejected improvements. |
| Existing model.py backup needed | Always `cp model.py model.py.bak` before overwriting. Inform the user the backup exists. |

---

## Handling Ambiguity

When unsure about architecture:

- **Benchmark path**: Prefer the paper's exact approach. If the paper is vague, check the code. If no code, implement the most standard interpretation of the described architecture.
- **Fresh path**: Propose the simplest viable architecture and note it as a starting point. Autoloop will optimize from there. When in doubt between two approaches, propose both as baseline + improvement.

When unsure about framework vs reimplementation:

- If `implementation_analysis.adaptation_strategy` is set, follow it.
- If not set, check if the paper's code uses a framework (detectron2, mmdet, etc.). If yes -> `wrap_framework`. If standalone PyTorch -> `direct_adapt`. If no code -> `reimplement`.

---

## Claim Strength Reference

This hierarchy applies when the user approves the optional EXP-CLAIM experiment:

| Confidence Level | Requirements |
|---|---|
| **Strong** | Reproduced baseline + beat it + multiple seeds + ablation + p < 0.05 |
| **Moderate** | Beat reported numbers but reproduction was partial (within 2x tolerance) |
| **Weak** | Beat on single run or different evaluation setup |
| **Unsafe** | Different metric, different split, single run, no baseline reproduction |

Only a **Strong** claim should result in EXP-CLAIM `"passes": true`.

For pipeline validation purposes,
the core experiment (reproduce baseline) with grafted dependencies is sufficient -- **Moderate** confidence is acceptable without running ablation or statistical claim experiments.
