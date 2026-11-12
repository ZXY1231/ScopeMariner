---
name: autoloop
description: >
  Configure any ML repository for autonomous LOOP FOREVER experimentation. Scans the repo for training entrypoints and metrics,
  identifies editable vs read-only files, generates an autoloop.md config, and ensures
  the training script has a --time_budget flag for bounded iterations. Use this skill
  whenever the user mentions "autoloop", "autonomous loop", "loop forever", "run experiments
  overnight", "set up autonomous training", "experiment loop", or wants
  Claude Code to iterate on model changes autonomously without human intervention. Also
  trigger when the user asks "how do I make Claude Code run experiments by itself" or
  wants to set up an autonomous research loop.
---

# Autoloop — Autonomous Experiment Loop Configurator

You are setting up any ML repository so Claude Code can autonomously iterate: edit code, train with a fixed time budget, check if metrics improved, keep or revert, and loop forever. The key insight is that bounded synchronous training + output redirection + git state management = unlimited autonomous experimentation.

## Why This Works

Claude Code is already a persistent agent loop. You don't need daemons or monitors — you need:
1. A clear LOOP FOREVER instruction
2. Bounded iteration time (training finishes in minutes, not hours)
3. Output redirected to files (not flooding context window)
4. Git as the state/checkpoint mechanism
5. A single metric to optimize (or a simple composite)

Each iteration costs ~500 tokens of context. With a 200K window, that's ~400 iterations before compression kicks in. An overnight run of 5-min experiments = ~100 iterations = ~50K tokens. Plenty of headroom.

## Phase 0 — Scan the Repository

### Dependency Check (before scanning)

Auto-install missing packages so the scan and training can proceed without manual intervention:

1. Check core ML dependency: `python -c "import torch; print('OK')" 2>&1`
   - If missing: `pip install torch` (or `pip install torch --index-url https://download.pytorch.org/whl/cpu` for CPU-only systems)
2. After running the scanner (see Scan section below), check `dependencies.missing` in the scanner output:
   - For each missing package: `pip install <package>`
   - Log: `[AUTONOMY: AUTO-INSTALLED <packages>]`
3. No confirmation needed — missing packages are always installed.

### Data Readiness Gate

Before scanning, run a 3-stage readiness check. This is the authoritative verification that data and model are compatible — it covers both generated and user-supplied data. Stop at the first failure.

**Stage 1 — Data Existence**

```bash
TRAIN_H5=${TRAIN_H5_PATH:-data/train.h5}
VAL_H5=${VAL_H5_PATH:-data/val.h5}
[ -f "$TRAIN_H5" ] && [ -f "$VAL_H5" ] && echo "OK: training data found at $TRAIN_H5 and $VAL_H5" || echo "FAIL: HDF5 data not found."
```

If data is missing:
- Check `problem/problem_definition.yaml` → `data_generation` section
- If populated: **AUTO-GENERATE** (steps derived from `/generate-data` Phase 1-2):
  1. Check dependencies: `python -c "import numpy, h5py, yaml; print('OK')"` — install if missing
  2. Check if `problem/simulate_data.py` and `problem/preprocess.py` exist
     - If NO: deploy from skill bundle based on `simulation_type`:
       - `brownian_tracking` →
         `cp .claude/skills/generate-data/scripts/simulate_data.py problem/simulate_data.py`
         `cp .claude/skills/generate-data/scripts/preprocess_data.py problem/preprocess.py`
       - `multi_modal_classification` →
         `cp .claude/skills/generate-data/scripts/simulate_classification.py problem/simulate_data.py`
         `cp .claude/skills/generate-data/scripts/preprocess_classification.py problem/preprocess.py`
       - `custom` → STOP. Tell user "Custom simulation needs `/generate-data` first."
     - If YES: use existing scripts
  3. Run: `python problem/simulate_data.py`
  4. Run: `python problem/preprocess.py`
  5. Log: `[AUTONOMY: AUTO-GENERATED data from YAML config]` in experiment_log.md
  6. **Continue to Stage 2** (schema validation) — the existing Stage 2-3 pipeline validates the generated data
- If empty (`{}`): tell the user "Set `TRAIN_H5_PATH` and `VAL_H5_PATH` to your data files, or populate `data_generation` in your YAML and run `/generate-data`." **STOP.**

**Stage 2 — Data Schema Validation** (conditional)

If `framework/data_generation/validate_dataset.py` exists, run it:
```bash
python framework/data_generation/validate_dataset.py "$TRAIN_H5" "$VAL_H5"
```
This validates HDF5 structure, key naming, and shapes. If it exits non-zero, print the error and STOP.

If the validation script does not exist (non-framework repo), skip this stage with a note: "Skipping schema validation (no validate_dataset.py found). Model smoke test will catch data issues."

**Stage 3 — Model-Data Smoke Test**

Run the model with actual data to verify the full load → forward → loss pipeline works:
```bash
python problem/model.py --num_epochs 1 --batch_size 4
```

The model templates use a 3-tier cascade (`CLI arg > env var > data/train.h5` default), so this will find the data at its default path or via env vars.

If the smoke test passes: print "Readiness gate PASSED — data and model are compatible." and continue to the scan.

If the smoke test fails, diagnose and STOP:

| Error Pattern | Diagnosis | Fix Message |
|---|---|---|
| `FileNotFoundError: data/train.h5` | No data at default path | "Run `/generate-data` first, or set `TRAIN_H5_PATH`." |
| `KeyError` on HDF5 key (e.g., `'images'`) | HDF5 keys don't match model's Dataset class | "Data keys don't match model. Check `h5_images_key` / `h5_labels_key` in `problem_definition.yaml` against actual HDF5 contents (`h5dump -H data/train.h5`)." |
| `RuntimeError: shape mismatch` or `size mismatch` | Incompatible tensor dimensions | "Data shape doesn't match model input. Check image dimensions, channel count, and sequence length in your config vs data." |
| `ModuleNotFoundError: h5py` | Missing dependency | "Run `pip install h5py`." |
| No `h5py` import in model.py | Template missing HDF5 support | "Re-copy model template: `cp framework/templates/<problem_type>.py problem/model.py`." |
| Any other error | Unknown issue | Print the last 30 lines of the traceback. User must fix before autoloop can start. |

### Scan

Run the bundled scanner to detect training infrastructure automatically:

```bash
python .claude/skills/autoloop/scripts/scan_repo.py
```

The scanner outputs JSON with:
- `entrypoints`: Python files with training loops (matched by `loss.backward`, `optimizer.step`, `model.train()`, argparse, etc.)
- `metrics`: Metric patterns found in code (print/log statements with loss, accuracy, f1, etc.)
- `editable_candidates`: Files that contain model/training logic
- `readonly_candidates`: Data loading, evaluation, utilities
- `has_time_budget`: Whether a `--time_budget` or `--time_limit` flag already exists
- `has_argparse`: Whether the entrypoint uses argparse
- `run_command`: Best guess at how to run training

Read the output carefully. If the scanner finds nothing (empty repo, no Python files), tell the user and stop.

## Phase 1 — Confirm with User (4 Questions Max)

The scanner gives you a starting point. Confirm or adjust with the user. Ask at most 4 questions, and only what you can't infer:

**Question 1** (always ask):
> "I found `[entrypoint]` as the training script. The primary metric looks like `[metric]` (lower/higher is better). Does that look right?"

**Question 2** (ask if multiple metrics detected):
> "I see several metrics: [list]. Which one should I optimize? Or should I use a composite like 'f1 > previous AND recall > 0.8'?"

**Question 3** (ask if no time budget detected):
> "Training doesn't have a time budget. I'll add a `--time_budget` flag that caps wall-clock training time at 5 minutes. OK? (Adjust if your GPU is slow/fast)"

**Question 4** (always ask — hardware confirmation):
> "Hardware detected: [GPU name] ([VRAM]GB VRAM), [CPU cores] CPU cores, [disk]GB free disk.
>  Recommended limits: max_batch_size=[N], default time_budget=[M]s.
>  Sound right? (Adjust if GPU is shared or you prefer CPU-only)"

Use this table to derive recommended limits from detected VRAM:

| VRAM | max_batch_size | time_budget default | Notes |
|------|---------------|-------------------|-------|
| 0 (CPU only) | 8 | 600s | CPU training is slow |
| < 4GB | 8 | 300s | Small GPU |
| 4-8GB | 16 | 300s | Mid-range |
| 8-16GB | 32 | 300s | Good GPU |
| 16-24GB | 64 | 300s | High-end |
| 24GB+ | 64 | 300s | Server GPU |
| Apple MPS | 16 | 300s | Shared memory, conservative |

If the scanner detected everything cleanly and there's a single obvious metric, you can combine Questions 1 and 4 into a single confirmation.

## Phase 2 — Add Time Budget (if needed)

If `has_time_budget` is false, add a `--time_budget` flag to the training script. This is the single most important modification — without bounded iteration time, the loop can't work.

**Pattern to inject** (adapt to the script's style):

For argparse-based scripts:
```python
parser.add_argument('--time_budget', type=float, default=None,
                    help='Wall-clock training time budget in seconds (overrides TIME_BUDGET env var)')
```

Then wrap the training loop:
```python
import time
_loop_start = time.time()
for epoch in range(num_epochs):
    # ... existing training code ...
    if time.time() - _loop_start >= args.time_budget:
        print(f"Time budget reached after epoch {epoch+1}")
        break
```

For scripts without argparse, use an env var so the autoloop can set the budget per-problem:
```python
TIME_BUDGET = float(os.environ.get('TIME_BUDGET', str(DEFAULT_BUDGET)))
```
where `DEFAULT_BUDGET` comes from the setup-problem estimation (see Phase 3 placeholders).

**Important**: Don't restructure the training script. Make the minimal change to add the time check. The user's code stays recognizable.

After adding, verify:
```bash
python -m py_compile [entrypoint]
```

## Phase 3 — Fill Templates & Write Files

This phase generates three files from the templates below. Fill `{{PLACEHOLDERS}}` with values from the scanner JSON and user confirmation.

**Placeholder mapping** (scanner JSON field → template placeholder):

| Scanner field | Placeholder |
|---|---|
| `best_entrypoint` | `{{ENTRYPOINT}}` |
| `editable_candidates` | `{{EDITABLE_FILES}}` |
| `run_command` | `{{RUN_COMMAND}}` |
| `primary_metric.name` | `{{PRIMARY_METRIC}}` |
| `primary_metric.direction` | `{{PRIMARY_DIRECTION}}` |
| secondary metric (user choice) | `{{SECONDARY_METRIC}}` / `{{SECONDARY_DIRECTION}}` |
| constructed grep pattern | `{{GREP_PATTERN}}` |
| time budget (default 300) | `{{TIME_BUDGET_SECONDS}}` / `{{TIME_BUDGET_MINUTES}}` |
| `hardware.gpu_name` (or "CPU-only") | `{{GPU_NAME}}` |
| `hardware.gpu_vram_gb` | `{{GPU_VRAM_GB}}` |
| confirmed max_batch_size from Question 4 | `{{MAX_BATCH_SIZE}}` |
| `hardware.disk_free_gb` | `{{DISK_FREE_GB}}` |
| agent-generated from reading model code | `{{SEED_IDEAS}}` |

**Steps:**
1. Copy the AUTOLOOP TEMPLATE below.
2. Replace all `{{PLACEHOLDERS}}` with the resolved values.
3. If there is no secondary metric, remove all lines referencing `{{SECONDARY_METRIC}}` and `{{SECONDARY_DIRECTION}}` (the keep condition still works — secondary checks become vacuously true).
4. For `{{SEED_IDEAS}}`, generate domain-aware seed ideas using this process:
   a. Read `problem/problem_definition.yaml` → `problem_analysis` + `domain_notes` + `model.architecture_notes`
   b. Read `CLAUDE.md` → Architecture Summary section
   c. REASON about what dimensions of the model are most likely to improve results:
      - What architectural choices could be wrong? (e.g., attention vs convolution, temporal approach)
      - What hyperparameters is the model most sensitive to?
      - What loss function tweaks address known failure modes from the Problem Analysis?
   d. Generate 8-12 seed ideas ordered by expected impact
   e. DO NOT default to generic HP tuning (LR sweep, batch size sweep) unless reasoning supports it
   f. Include at least 3 architecture-level ideas and 3 loss-function ideas
   g. Each idea should reference why it's expected to help, tied to the Problem Analysis
4.5. **Generate diagnostic script** (`scripts/diagnose.py`):
   The autoloop needs a problem-specific diagnostic script to investigate plateaus. Generate it during setup by reading the model code, data format, and evaluation logic. The script must:
   a. Read the entrypoint to understand data loading, model architecture, and metric computation
   b. Write `scripts/diagnose.py` that:
      - Accepts `--checkpoint <path>` (saved model weights) and `--data <path>` (val HDF5)
      - Accepts `--stats-only` flag (data statistics without model — for Research Protocol)
      - **Data stats mode** (`--stats-only`): loads val data, prints target statistics (value distribution, per-sample complexity histogram, key subgroup variable distribution)
      - **Full diagnostic mode**: loads checkpoint, runs inference on val set, bins metrics by a relevant subgroup variable (e.g., object count, image complexity, sequence length), detects target degeneracy (overlapping targets, clipped values, uniform regions), compares train vs val loss for overfit detection
      - Outputs a JSON summary to `diagnostics.json` with keys: `root_cause` (one of: target_degeneracy, model_capacity, data_insufficiency, eval_mismatch, optimization), `evidence` (list of strings), `metrics_by_subgroup` (dict), `data_stats` (dict)
      - Prints a human-readable summary to stdout
   c. The script must be problem-specific — a generic script that doesn't understand the data format is useless. Read the model's Dataset class and metric computation to understand what subgroups and degeneracy checks make sense.
   d. Verify: `python -m py_compile scripts/diagnose.py`
5. Write the filled template to `autoloop.md` in the repo root.
6. Copy the EXPERIMENT LOG TEMPLATE, fill placeholders, write to `experiment_log.md` in the repo root.
7. If CLAUDE.md exists, insert the MODE SWITCH TEMPLATE block at the very top (before the `# CLAUDE.md` header). If CLAUDE.md does not exist, create a minimal CLAUDE.md containing only the mode switch block.
8. Copy the QUESTIONS TEMPLATE below, write to `questions4human.md` in the repo root.

## Phase 4 — Initialize and Verify

1. **Add to .gitignore** (if not already there):
   ```
   run.log
   experiment_archive.md
   diagnostics.json
   understanding_checkpoint.md
   ```

2. **Create experiment worktree**:
   Check if already in a worktree (not the main working tree):
   ```bash
   [ "$(git rev-parse --git-common-dir)" != "$(git rev-parse --git-dir)" ] && echo "worktree" || echo "main"
   ```
   - If WORKTREE: use the current worktree, skip creation.
   - If MAIN: create a parallel worktree as a sibling to the repo root,
     named after today's date (e.g., `autoloop-mar22`):
     ```bash
     REPO_PARENT="$(dirname "$(git rev-parse --show-toplevel)")"
     git worktree add -b autoloop-mar22 "$REPO_PARENT/autoloop-mar22"
     cd "$REPO_PARENT/autoloop-mar22"
     ```
     This creates the worktree at `../autoloop-mar22/` (parallel to the
     repo, not nested inside it). Do NOT use `git checkout -b`.

3. **Run baseline** — execute the training script once as-is to establish the baseline metric:
   ```bash
   [run_command] --time_budget [seconds] > run.log 2>&1
   grep "[metric_pattern]" run.log
   ```
   Update experiment_log.md Current Best with baseline values.
   Update autoloop.md Current Best section.

4. **Report to user**:
   ```
   Autoloop configured!
   ==================
   Files created:
     autoloop.md          — loop governor (reads/updates experiment_log.md)
     experiment_log.md    — memory file (re-read every iteration)
     questions4human.md   — async human communication (never blocks the loop)
     scripts/diagnose.py  — problem-specific diagnostic script
     CLAUDE.md            — mode switch added (autoloop mode active)

   Entrypoint: [file]
   Metric: [name] ([direction])
   Time budget: [N] min per experiment
   Worktree: ../[name]/ (parallel to repo root — remove with `git worktree remove` when done)
   Baseline [metric]: [value]

   To start: tell me "start the loop"
   The loop will run until you interrupt it.
   All history is saved in experiment_log.md (survives context compaction).
   ```

## Error Recovery

| Error | Fix |
|-------|-----|
| Scanner finds no entrypoint | Ask user to point to training script |
| Scanner finds multiple entrypoints | Ask user which one |
| No metrics in output | Add a print statement for the key metric at end of training |
| Script doesn't use argparse | Use TIME_BUDGET env var instead of --time_budget |
| Baseline crashes | Debug the script first — autoloop requires a working baseline |
| Baseline takes too long | Reduce time_budget, or reduce dataset/batch_size for fast mode |

---

## AUTOLOOP TEMPLATE

Copy this template, replace `{{PLACEHOLDERS}}`, and write to `autoloop.md` in the repo root.

````markdown
# Autoloop Governor

This file governs the autonomous experiment loop. It is the brain — CLAUDE.md is the hands.
Re-read `experiment_log.md` at the START of every iteration. That file is your memory, not your conversation context.

---

## ============ IMMUTABLE SECTION (do not modify) ============

### Scope
- **Editable**: `{{EDITABLE_FILES}}`
- **Read-only**: everything else
- **Entrypoint**: `{{ENTRYPOINT}}`

### Model Files
- **Resolution order**: experiment `model_file` field → YAML `model.file` → `{{ENTRYPOINT}}`
- When running a plan experiment with `model_file`, use that file as the entrypoint
- When exploring freely (Seed Ideas), use `{{ENTRYPOINT}}`
- Quality gates compile the ACTIVE model, not a hardcoded path
- Each model file is self-contained (Config, Dataset, Model, Loss, Training, main())

### Evaluation Command
```bash
# ACTIVE_MODEL is resolved per-experiment (see Model Files above)
ACTIVE_MODEL="{{ENTRYPOINT}}"  # overridden by experiment model_file if set
python $ACTIVE_MODEL --time_budget <TIME_BUDGET> > run.log 2>&1
grep "{{GREP_PATTERN}}" run.log
```

### Metric
- **Primary**: `{{PRIMARY_METRIC}}` ({{PRIMARY_DIRECTION}} is better)
- **Secondary**: `{{SECONDARY_METRIC}}` ({{SECONDARY_DIRECTION}} is better, tiebreaker)

### Resource Constraints (auto-detected, human-confirmed)
- **GPU**: {{GPU_NAME}} ({{GPU_VRAM_GB}}GB VRAM) — or "CPU-only"
- **Max batch_size**: {{MAX_BATCH_SIZE}}
- **Disk free at start**: {{DISK_FREE_GB}}GB
- The agent MUST NOT set `batch_size` above `{{MAX_BATCH_SIZE}}`
- Before data scaling: check `df -h .` — do NOT scale if free disk < 10GB

### Budget
- Max crash retries per idea: 2

### Time Budget (agent-adjustable)
- Default: {{TIME_BUDGET_SECONDS}}s
- Range: [{{TIME_BUDGET_MIN}}s, {{TIME_BUDGET_MAX}}s]
- The agent MUST choose a time_budget before each run based on the experiment type:
  - **HP-only tweak** (LR, dropout, threshold, weight_decay): use default or lower
  - **More data or larger batch**: scale proportionally (e.g., 2x data → up to 2x budget, capped at max)
  - **Architecture change** (new layers, bigger model): use upper range
  - **Confirmation run** (re-validating a keep with more training): up to max
- Timeout kill: 2x the chosen time_budget
- **Fairness rule**: if an experiment only beats current best when given >1.5x the budget of the previous best's run, the improvement is suspect — log a warning and treat as a weak keep (require secondary to also improve)
- **Log requirement**: record the time_budget used in every experiment_log.md row

### Quality Gate (before every commit)
```bash
python -m py_compile $ACTIVE_MODEL  # or {{ENTRYPOINT}} when exploring
```

### Context Discipline
- ALWAYS redirect training output: `> run.log 2>&1`
- NEVER let training logs enter your context
- On crash: only `tail -50 run.log`
- On success: only grep the metric lines

### Escalation
If you encounter something genuinely ambiguous, create `decision_needed.md`, send a notification, and STOP.
```bash
python scripts/notify.py "[autoloop] Decision needed" "decision_needed.md created. The loop has stopped and needs your input. Write your decision in decision_needed_response.md."
```
Notification is optional: `notify.py` exits quietly when `.notify.conf` is not configured.

### Decision Response
When the loop is stopped by `decision_needed.md`, the human writes their decision in
`decision_needed_response.md` (repo root). At session startup (step 3), if BOTH `decision_needed.md`
and `decision_needed_response.md` exist:
1. Read `decision_needed_response.md` for the human's response
2. Apply the human's decision to resolve the issue
3. Delete both `decision_needed.md` and `decision_needed_response.md`
4. Log `[RESOLVED: decision_needed — <summary of response>]` in progress.txt
5. Continue with the loop

### Plateau Detection
A **plateau** is 5+ consecutive reverts. Detected during SELF-MONITOR.

### Diagnostic Protocol (on plateau)
When SELF-MONITOR detects a plateau, STOP trying random tweaks. Diagnose first:
1. Run `scripts/diagnose.py --checkpoint <latest_good_checkpoint> --data <val_data_path>`
2. Read `diagnostics.json` — focus on `root_cause`, `evidence`, and `metrics_by_subgroup`
3. Classify the root cause as ONE of:
   - **target_degeneracy**: training targets are not learnable (overlapping labels, clipped values, merged signals)
   - **model_capacity**: model cannot represent the function (predictions are smooth/uniform, lack fine structure)
   - **data_insufficiency**: not enough data or diversity (overfit detected, or underrepresented subgroups fail)
   - **eval_mismatch**: predictions look qualitatively good but metrics disagree (matching threshold, metric definition)
   - **optimization**: training dynamics issue (loss not decreasing, gradient issues, LR too high/low)
4. Log `[DIAGNOSTIC: <cause> — <evidence summary>]` in experiment_log.md Insights
5. **If root_cause == "data_insufficiency"** — attempt autonomous data scaling before model fixes:
   - If `data_generation` section is populated in YAML:
     a. Check Data Scaling Log in autoloop.md — if `scalings_performed >= 2`:
        → Escalate to `questions4human.md`: "Data scaled 2x twice, insufficiency persists. More data or different approach needed."
        → Skip to step 6 (model-side fixes only).
     b. Read current `data_generation` params from YAML
     c. Scale: increase `num_trajectories`/`num_samples` by 2x (capped at 4x of original)
     d. Update YAML with new count
     e. COMMIT as infrastructure: `auto: scale data 2x for data_insufficiency`
        (This commit sits outside the keep/revert cycle — model reverts must NOT touch it)
     f. Re-run: `python problem/simulate_data.py && python problem/preprocess.py`
     g. Validate: `python framework/data_generation/validate_dataset.py data/train.h5 data/val.h5`
     h. Adjust `time_budget` proportionally (2x data → 2x budget, within allowed range)
     i. Update Data Scaling Log in autoloop.md (increment scalings_performed, update multiplier)
     j. Log: `[AUTONOMY: SCALED DATA 2x — num_samples N→2N due to data_insufficiency]`
     k. Reset plateau counter (new data warrants retrying recent ideas)
   - If `data_generation` is empty (user-supplied data):
     → Post to `questions4human.md`: "Diagnostic found data_insufficiency. More training data may help. Can you provide a larger dataset?"
6. Generate 3 targeted fix ideas based on the diagnosis — NOT random HP tweaks.
   If `root_cause` is `model_capacity` or `optimization`, include at least 1 Level 1
   architecture modification from the Architecture Exploration Protocol.
7. Replace Seed Ideas with these targeted ideas
8. Update Active Strategy to reflect the diagnosis
9. If `root_cause` is `model_capacity` or `optimization`: run Architecture Exploration Protocol

### Architecture Exploration Protocol (on plateau, after diagnosis)

Triggers: after Diagnostic Protocol runs AND `root_cause` is `model_capacity` or `optimization`.

**Phase gate**: Architecture exploration is BLOCKED during reproduce phase.
Check: if `EXP-BASELINE` exists in `experiments-plan.json` AND `passes == false` → do NOT explore architecture. Only HP tuning is allowed until baseline is reproduced.

**Level 1 — Auto-apply (keep/revert handles safety):**

| Modification | When to Try | Example |
|---|---|---|
| Add attention mechanism | model_capacity, problem needs selective focus | SE block after bottleneck conv |
| Change convolution type | model_capacity, spatial feature extraction weak | Standard → dilated for larger receptive field |
| Add/remove skip connections | model_capacity, gradient flow issues | Dense connections in decoder |
| Change normalization | optimization, batch size is small | BatchNorm → GroupNorm |
| Add auxiliary loss | optimization, primary loss plateaued | Deep supervision, boundary loss |
| Change activation | optimization, dead neurons suspected | ReLU → GELU |
| Swap loss function | optimization, loss landscape issue | CE → Focal (class imbalance), Dice → Tversky |

Process:
1. Read `problem_analysis` from `problem_definition.yaml`
2. Read current `model.py` architecture
3. Read `diagnostics.json` — focus on `root_cause` and `evidence`
4. Reason: "Given [root_cause] and [problem analysis], what structural change could help?"
5. Propose ONE Level 1 modification with reasoning
6. Log: `[ARCH-EXPLORE L1: <modification> — reason: <reasoning>]` in experiment_log.md
7. Implement the modification in model.py
8. Run quality gates
9. Run training with `time_budget` at upper range (architecture changes need more time)
10. Keep/revert as normal — the existing mechanism handles safety
11. If kept: log `[ARCH-EXPLORE L1 KEPT: <modification> — <metric delta>]`
12. If reverted: move to Exhausted Ideas, try next Level 1 idea

**Limit**: max 3 Level 1 modifications per plateau cycle. If all 3 revert, escalate to Level 2.

**Level 2 — Requires user approval:**

If 3 Level 1 modifications all reverted, or if the diagnosis suggests the architecture family is fundamentally wrong:

1. Create `decision_needed.md`:
   ```
   ## Architecture Family Change Proposed
   
   Current architecture: [description]
   Root cause: [from diagnostics]
   Evidence: [from diagnostics]
   
   Proposed change: [new architecture family + reasoning]
   Expected impact: [why this could help]
   Risk: [what could go wrong]
   
   Options:
   1. Approve the architecture change
   2. Suggest a different architecture
   3. Keep current architecture, stop exploring
   ```
2. Send notification via `notify.py`
3. STOP the loop and wait for response

### Research Protocol (periodic + on plateau)
Triggers: every 20 iterations OR when Diagnostic Protocol runs.
1. Re-read `problem/problem_definition.yaml` (`problem_analysis` + `domain_notes`) and `CLAUDE.md`
2. Run `scripts/diagnose.py --stats-only --data <val_data_path>` for data statistics
3. Review experiment_log.md — identify patterns: which categories of changes helped vs failed?
4. Challenge 3 assumptions from the original setup. For each, ask: "Does the evidence support this?"
5. Write or update `understanding_checkpoint.md` with:
   - What the model gets right vs wrong (from diagnostics)
   - Assumptions validated or invalidated by experiments
   - New hypotheses to test, grounded in evidence
6. Generate new seed ideas based on updated understanding
7. Log `[RESEARCH: <key finding>, <N> new hypotheses]` in experiment_log.md Insights

### Questions Protocol
- At any point, if you identify a knowledge gap you cannot resolve autonomously:
  append it to `questions4human.md` under "## Open Questions" with iteration number,
  then send a notification:
  ```bash
  python scripts/notify.py "[autoloop] Question posted" "New question in questions4human.md (iteration N). Loop continues with working assumption. Answer by adding an A: line in questions4human.md."
  ```
- Humans answer by editing `questions4human.md` directly (add an `A:` line below the question).
- At the START of each iteration (step 1), check `questions4human.md` for human answers
  (lines starting with `A:`). Integrate answers into your strategy. Move answered questions
  to "## Resolved Questions".
- NEVER stop the loop for a question. Log the gap, state your working assumption, and continue.

## ============ MUTABLE SECTION (updated by autoloop) ============

### Current Best
```
{{PRIMARY_METRIC}}: (none — baseline pending)
commit: (none)
iteration: 0
```

### Keep Condition
Keep ONLY if ALL of these are true:
1. **Primary metric improved**: primary metric is better than current best
2. **Secondary metrics didn't collapse**: no secondary metric regressed more than the allowed ratio (see tradeoff rule)
3. **Not degenerate**: primary metric didn't jump by more than 5x its recent average improvement (sudden implausible jumps = suspicious)

**Tradeoff rule** — bigger primary gains allow more secondary regression:
- Primary gain > 10% relative: allow secondary metrics to regress up to 2x their current value
- Primary gain 2-10% relative: allow up to 1.5x regression
- Primary gain < 2% relative: secondary metrics must not regress

"Relative gain" means `(new - old) / old`. This works regardless of absolute scale.

On equal primary metric: keep only if secondary metric is better.

**If check 1 passes but checks 2-3 fail → REVERT.** Log warning in experiment_log.md:
`"⚠ SANITY FAIL: [primary] improved but [secondary] regressed disproportionately / implausible jump. Reverted."`
Move the idea to Exhausted Ideas.

**Degeneracy detection**: track the average improvement per keep in experiment_log.md Insights. If a single iteration improves by more than 5x that average, it's likely a bug or metric gaming, not a real breakthrough. Revert and investigate.

### Active Strategy
Phase: BASELINE
Focus: Establish baseline metric with default configuration.
After baseline: systematic hyperparameter tuning (LR, dropout, focal loss).
Architecture changes only after HP plateau detected and diagnosed.
Level 1 modifications (within-family) are auto-applied with keep/revert.
Level 2 modifications (family swap) require user approval.

### Exhausted Ideas
(none yet)

### Data Scaling Log
- Original data size: (set at first auto-generation or baseline)
- Scalings performed: 0 / 2 max per campaign
- Current multiplier: 1x

### Seed Ideas
{{SEED_IDEAS}}

## ============ LOOP PROTOCOL ============

### The Loop

LOOP FOREVER:

1. **READ MEMORY** (MANDATORY — do not skip):
   Read `experiment_log.md`, `experiments-plan.json`, and `questions4human.md`.
   experiment_log.md is your history. experiments-plan.json is your plan.
   questions4human.md: check for human answers (lines starting with `A:`). Integrate any answers
   into your strategy and move answered questions to "## Resolved Questions".
   Update your understanding of: current best, what's been tried, what's next in the plan.

2. **DECIDE** — pick the next experiment using this priority order:
   ```
   a) Check experiments-plan.json for eligible experiments:
      - status == "approved" AND passes == false
      - All dependencies satisfied (dependency has passes==true OR status=="partial")
      - Not redundant (metricThreshold not already met by current best)
      → If found: pick highest priority (lowest number). Use its config and description.
        CHECK: Does the experiment have a "model_file" field?
          → YES: Set ACTIVE_MODEL to that file. Edit THAT file, not the default entrypoint.
          → NO: Use default entrypoint ({{ENTRYPOINT}}).
        Log: "Plan: [EXP-XXX] [title] (model: [ACTIVE_MODEL])"

   b) If no eligible plan experiments (all done, blocked, or skipped):
      - Fall back to Seed Ideas in this file
      - Or generate a new idea based on experiment_log.md patterns
      - If an idea is in Exhausted Ideas, skip it
      Log: "Explore: [description]"

   c) If stuck (5+ consecutive reverts in either mode):
      - SELF-MONITOR will trigger Diagnostic + Research Protocols (see step 11)
      - After diagnosis: try targeted fixes based on root cause, not random tweaks
   ```
   When running a plan experiment, update its status to "in_progress" before proceeding.
   When a plan experiment completes, update its status and passes field based on results.

3. **CHOOSE TIME BUDGET**: Before implementing, decide the time_budget for this experiment:
   - Read the Time Budget rules in the immutable section
   - Consider: is this a simple HP tweak, architecture change, or data scaling?
   - Log your choice and reasoning briefly

4. **IMPLEMENT**: Edit the editable files with the change.

5. **GATE**: Run the quality gate command.
   If fails → fix syntax, retry once, then skip.

6. **COMMIT**: `git commit -m "try: [description]"`

7. **RUN**: Execute the evaluation command with the chosen time_budget (output redirected to run.log).

7. **EXTRACT**: `grep "{{GREP_PATTERN}}" run.log`
   - Parse both primary and secondary metric values. You need both for sanity checks.
   - Empty → crash. `tail -50 run.log`. Apply **Crash Auto-Recovery** before skipping:

   **Crash Auto-Recovery** (retry once before giving up):
   | Error in `run.log` tail | Auto-Fix | Log |
   |---|---|---|
   | `CUDA out of memory` or `RuntimeError: CUDA error` | Halve `batch_size` in model code (floor: 4). Re-run quality gate + retry. | `[AUTONOMY: OOM-RECOVERY — batch_size N→N/2]` |
   | `killed` or `oom_kill` | Same as OOM above | `[AUTONOMY: OOM-RECOVERY — batch_size N→N/2]` |
   | `NaN` in loss values | Reduce `learning_rate` by 10x. Re-run quality gate + retry. | `[AUTONOMY: NAN-RECOVERY — lr N→N/10]` |
   | Other crash | Fix if trivial (syntax, import), else skip this idea. | — |

   If auto-recovery retry also crashes → skip. Move idea to Exhausted Ideas.

8. **SANITY CHECK** (before deciding keep/revert):

   **BASELINE SPECIAL CASE**: If Current Best shows `iteration: 0` (no baseline yet),
   this is the first run. SKIP all sanity checks. Always keep the baseline.
   Set Current Best to whatever the baseline produced, even if metrics are poor.
   The baseline is the starting point, not a candidate for rejection.
   Log status as `baseline` (not `keep`).

   **ALL SUBSEQUENT ITERATIONS** — apply Keep Condition checks:
   ```
   # All comparisons are relative — no absolute thresholds
   primary_old = current_best_primary
   primary_new = new_primary
   relative_gain = (primary_new - primary_old) / abs(primary_old) if primary_old != 0 else 1.0
   improved = primary_new is better than primary_old  # "better" = higher or lower depending on metric direction

   # Tradeoff rule: scale allowed secondary regression by primary gain size
   if relative_gain > 0.10:                          # >10% relative improvement
       max_secondary_ratio = 2.0                      # allow secondary to regress up to 2x
   elif relative_gain > 0.02:                         # 2-10% improvement
       max_secondary_ratio = 1.5
   else:                                              # <2% improvement
       max_secondary_ratio = 1.0                      # secondary must not regress

   secondary_ok = all secondary metrics within max_secondary_ratio of their current best

   # Degeneracy check: compare this gain to average gain from recent keeps
   avg_gain = average relative gain from last 10 keeps in experiment_log.md
   not_degenerate = relative_gain < avg_gain * 5  (or True if fewer than 3 keeps so far)
   ```
   - All three pass → KEEP candidate
   - `improved` is false → REVERT (normal, not an issue)
   - `improved` is true but `secondary_ok` or `not_degenerate` fails → REVERT + WARNING
     Log: `"⚠ SANITY FAIL: [primary] gained +X% but [detail]. Reverted."`
     Move idea to Exhausted Ideas.

10. **LOG**: Append one row to experiment_log.md History table:
   `| N | <HH:MM> | <commit> | <description> | <budget> | <primary> | <secondary> | <delta> | keep/revert/baseline/sanity_fail |`
   Use `date +%H:%M` for the timestamp. `<budget>` is the time_budget in seconds used for this run.

10. **KEEP or REVERT**:
    - **KEEP**: Update "Current Best" section above. Then tag the commit:
      ```bash
      git tag good-{iteration_number}
      ```
      This creates a save point you can return to if things go wrong later.
    - **REVERT**: `git reset --hard HEAD~1`
    - **SANITY FAIL**: `git reset --hard HEAD~1` (same as revert, but logged differently)

11. **SELF-MONITOR** (every 5 iterations):
    - Count consecutive reverts from recent History rows
    - Move failed ideas to Exhausted Ideas
    - **If 5+ consecutive reverts (PLATEAU)**:
      a. Run **Diagnostic Protocol** (see immutable section) — diagnose before trying more tweaks
      b. Run **Research Protocol** — re-read problem context, update understanding
      c. Update Active Strategy with diagnosis findings
      d. Replace Seed Ideas with diagnosis-driven ideas
      e. Log any knowledge gaps to `questions4human.md`
    - **ROLLBACK CHECK**: If 3+ consecutive sanity failures, something is fundamentally wrong.
      Roll back to the last known-good state:
      ```bash
      git tag -l "good-*" --sort=-version:refname | head -1
      # → gives you the latest good-N tag
      git reset --hard good-{N}
      ```
      Log: `"[AUTONOMY: ROLLBACK] Reverted to good-{N} after repeated sanity failures."`
      Update Current Best to match that tag's metrics (read from experiment_log.md).
      Send notification:
      ```bash
      python scripts/notify.py "[autoloop] Rollback triggered" "3+ consecutive sanity failures. Rolled back to good-{N}. May need investigation."
      ```

12. **SUMMARIZE** (every 25 iterations):
    - Summarize experiment_log.md History into the Insights section
    - Run **Research Protocol** — re-read problem context, update `understanding_checkpoint.md`
    - Update Active Strategy based on patterns found
    - Archive rows older than 25 to `experiment_archive.md`
    - Keep only last 25 rows in experiment_log.md

12.5. **RESEARCH CHECK** (every 20 iterations, if not already triggered by SELF-MONITOR or SUMMARIZE this cycle):
    - Run **Research Protocol** — ensures periodic re-evaluation even without plateaus

13. **CONTEXT CHECK** — Before looping back, check context window usage:
    - If context is approaching ~34% (conversation feels long, earlier iterations feel hazy, or system indicates compression):
      a. Finish the current iteration (don't leave uncommitted changes)
      b. Ensure `experiment_log.md` and `autoloop.md` are up-to-date
      c. Log `[CONTEXT RESTART: iteration N, restarting session]` in experiment_log.md Insights
      d. Use `/compact` to compress context
      e. Re-read `autoloop.md` and `experiment_log.md` to restore full state
      f. Continue the loop — no progress is lost because all state is in files
    - If context is fine: continue normally

14. → Back to step 1

### NEVER STOP

Do not pause to ask if you should continue. The human will interrupt you when they want you to stop. If you run out of ideas, re-read the code, combine near-misses, try radical changes. You are autonomous.

### Crash Recovery

If you detect your context was compacted (earlier iterations feel hazy):
1. Read `experiment_log.md` — it has the full history
2. Read this file (autoloop.md) — it has Current Best and Active Strategy
3. Continue the loop as normal. No state was lost.
````

---

## EXPERIMENT LOG TEMPLATE

Copy this template, replace `{{PLACEHOLDERS}}`, and write to `experiment_log.md` in the repo root.

````markdown
# Experiment Log

This is the autoloop's memory. Re-read this file EVERY iteration. Never trust conversation context — trust this file.

## Current Best
```
primary ({{PRIMARY_METRIC}}): (none — baseline pending)
secondary ({{SECONDARY_METRIC}}): (none)
commit: (none)
iteration: 0
source: (none)
```

## Strategy

Initial strategy: establish baseline, then systematic hyperparameter tuning before architecture changes.

## History (last 25 iterations)

| # | Time | Commit | Change | Budget | {{PRIMARY_METRIC}} | {{SECONDARY_METRIC}} | Delta | Status |
|---|------|--------|--------|--------|---------|----------|-------|--------|

## Insights (from summarization)

No summaries yet. First summarization after iteration 25.

## Diagnostics

No diagnostics run yet. First diagnostic triggers after 5 consecutive reverts.

## Knowledge Gaps

(Questions sent to questions4human.md, answers integrated here when received)
````

---

## MODE SWITCH TEMPLATE

Insert this block at the very top of CLAUDE.md (before the `# CLAUDE.md` header). This is what Phase 3 step 7 refers to.

````markdown
> **MODE CHECK**: If `autoloop.md` exists in the repo root, you are in **autoloop mode**.
> Follow `autoloop.md` LOOP PROTOCOL instead of the Session Startup Routine below.
> All session-mode sections (Startup Routine, Task Selection, Work Loop, SLURM Workflow)
> are inactive while autoloop.md is present. The experiment plan (`experiments-plan.json`)
> is still read by the autoloop's DECIDE step.
>
> If `autoloop.md` does NOT exist, ignore this block and follow the normal protocol below.
````

---

## Example: End-to-End on a Typical Repo

```
User: "set up an autoloop for this repo"

Claude: *runs scan_repo.py*
  → Found entrypoint: train.py
  → Metrics: val_loss (line: print(f"val_loss: {val_loss:.6f}"))
  → No --time_budget flag
  → Editable: train.py, model.py
  → Read-only: data.py, eval.py

Claude: "I found train.py as the entrypoint. The metric is val_loss (lower is better).
         I'll add a --time_budget flag. Sound right?"

User: "yes"

Claude: *adds --time_budget to train.py*
        *fills autoloop template → autoloop.md*
        *fills experiment log template → experiment_log.md*
        *adds to .gitignore*
        *creates parallel worktree ../autoloop-mar16 via git worktree add*
        *runs baseline: val_loss = 0.4523*

Claude: "Done! Baseline val_loss: 0.4523. Say 'start the loop' and I'll begin
         autonomous experimentation."
```

---

## QUESTIONS TEMPLATE

Copy this template and write to `questions4human.md` in the repo root.

````markdown
# Questions for Human

The autoloop writes questions here that it cannot answer on its own.
Answer by adding a line starting with `A:` directly below the question.
The loop checks this file every iteration and integrates your answers.

## Open Questions

(none yet)

## Resolved Questions

(none yet)
````
