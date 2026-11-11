# CLAUDE.md - 

> **Agent Instructions**: This file is the executable research protocol for **Claude Code** (the LLM implementation agent). It defines the complete autonomous workflow for developing a deep learning system. Core rules, decision tables, and operating procedures are here.

---

## Project Overview

**Goal**: 

**Branch**: `main`

---

# Agent Operating Instructions

You are a fully autonomous coding agent. You implement experiments, run quality gates, commit changes, log progress, **analyze SLURM training results**, and **decide what to do next** — all without human relay. When training results arrive, you evaluate them against milestone thresholds, determine a verdict, and either proceed with the next experiment or create `decision_needed.md` if the situation is genuinely ambiguous.

## Session Startup Routine

Every session, execute these steps IN ORDER before doing any work:

```
0. GREET: Output "Hello!" followed by a brief context check showing:
   current model version, current experiment state, and today's date.
1. Run `pwd` to confirm working directory
2. Run `git status` to check branch and uncommitted changes
3. CHECK: Does `decision_needed.md` exist?
   -> YES: STOP. Print its contents. Do nothing else. Wait for resolution.
   -> NO: Continue.
4. Read `progress.txt` (especially the Codebase Patterns section at top).
5. Run `git pull` to sync latest changes
5.5. CHECK: Does `pipeline_issues.json` exist?
   -> YES: Read it. For each issue where `"resolved": false`:
     - `severity: "fatal"` or `"error"` -> Print the issue. Apply Graduated Response Protocol.
     - `severity: "warning"` or `"info"` -> Log in progress.txt, continue.
   -> NO: Continue.
6. CHECK: Are any experiments `"status": "in_progress"` in `experiments-plan.json`?
   -> YES: Check if results exist for that experiment:
     - Primary: `results/EXP-XXX_*.json`
     -> Results exist: Analyze using decision tables below. Determine verdict.
     -> No results yet: Print waiting message.
   -> NO: Continue.
7. Read `experiments-plan.json` to find next task
8. If on HPC: Check `squeue -u $USER` for running jobs
```

## Task Selection Rules

1. Open `experiments-plan.json`
2. Filter: only experiments where `"status"` is `"approved"`
3. Among those, find experiments where `"passes": false`
4. Check `"dependencies"`: skip any experiment whose dependencies have not passed.
   **Dependency satisfaction**: A dependency is "met" if the experiment has `"passes": true` OR `"status": "partial"`.
4a. **Redundancy Check**: Cross-check eligible experiments' `metricThreshold` against best metrics from completed results. Skip if already satisfied.
5. Select the **highest priority** (lowest number) eligible experiment
6. Work on **EXACTLY ONE** experiment per session
7. **NEVER** pick experiments with `"status": "proposed"` — those await researcher approval

## Work Loop (Single Experiment)

```
IMPLEMENT -> TEST -> VERIFY -> COMMIT -> UPDATE -> LOG
```

1. **IMPLEMENT**: Read the experiment's `model_file` field in experiments-plan.json. If present, edit THAT file. If absent, edit the default model (from `model.file` in problem_definition.yaml). Make minimal, focused changes for this experiment only.
2. **TEST**: Run quality gates (see below)
3. **VERIFY**: Confirm the change works (local test or generate SLURM script)
4. **COMMIT**: `git commit -m "feat: [EXP-XXX] - [Title]"`
5. **UPDATE**: Set status in experiments JSON (`"in_progress"` for SLURM jobs, `"passes"` if verified locally)
6. **LOG**: Append progress entry to `progress.txt`

## Graduated Response Protocol

**Tier 1 — Self-Resolve**: Root cause identifiable from error messages/logs. Fix is safe. Apply fix, log `[SELF-RESOLVED: <issue> -> <fix>]`, commit with `fix:` prefix.

**Tier 1.5 — Critical Hotfix**: Issue affects pipeline/infrastructure beyond current experiment. Agent MAY fix if: (1) Infrastructure-only, (2) Prevents wasting SLURM runs, (3) Passes quality gates.

**Tier 2 — Proceed with Caveats**: Core hypothesis still evaluable despite the issue. Mark `"status": "partial"`, log caveat, continue.

**Tier 3 — Escalate**: Proceeding would waste a SLURM run or produce misleading conclusions. Create `decision_needed.md` and STOP.

## Adaptive Experiment Management

**a) Result-Driven Reprioritization**: When an experiment FAILS or is PARTIAL, agent MAY reprioritize related experiments. Log as `[REPRIORITIZE: EXP-XXX priority N->M, reason: ...]`.

**b) Auto-Generated Follow-Up Experiments**: When PARTIAL and the gap is a hyperparameter, agent MAY create follow-ups (e.g., `EXP-004a`). Max 2 per parent. Hyperparameter-only. Start as `"status": "approved"`.

**c) Redundancy Skip**: If a downstream experiment's goals are already met by prior results, mark `"status": "skipped"`.

**e) Audit Trail** — all autonomy actions must leave a clear trail:
- **progress.txt**: `[AUTONOMY: <action-type>]` prefix for all autonomous decisions
- **experiments JSON**: `"autonomy_log"` array on affected experiments
- **git commit**: `auto: [EXP-XXX] - <description>` prefix for autonomous actions

## Context Window Management

**Threshold**: 51% context usage. Write `session_state.json` at session start. Re-read at 51%.

## Critical Rules

- **DO NOT** remove experiments from the JSON
- **DO NOT** edit experiment descriptions, titles, or acceptance criteria
- **DO NOT** mark experiments as `"passes": true` without verification
- **DO NOT** work on multiple experiments in one session
- **DO** create `decision_needed.md` and STOP when uncertain
- **DO** leave the codebase in a clean, working state
- **DO** commit with clear messages: `feat: [EXP-XXX] - description`

## Code Conventions

- **Classes**: PascalCase. **Functions**: snake_case. **Config**: snake_case.
- Each model version is a **single self-contained Python file** in `problem/` or `problem/models/` (Config, Dataset, Model, Loss, Training, Inference, Plotting, `main()`).
- Multiple model files may coexist for different experiments. Each experiment's `model_file` field in experiments-plan.json specifies which file to use. The project-level `model.file` in problem_definition.yaml is the default.
- All `.sh` files MUST be in `scripts/`.
- Commit convention: `feat: [EXP-XXX] - description`. Prefixes: feat, fix, auto.

# Results Analysis — Decision Tables

When a `results/EXP-XXX_JOBID.json` file exists for an in-progress experiment, analyze it autonomously.

## Metric Extraction Table

| Metric | JSON Path | What to Check |
|--------|-----------|---------------|
| Job Status | `status` | `"completed"`, `"timeout"`, or `"failed"` |
| Timeout | `timeout` | `true` means SLURM killed job for wall time |
| Training Incomplete | `training_incomplete` | `true` means epochs_completed < expected |
| Training Stability | `epoch_history[*].train_loss` | Should decrease monotonically |
| Error Tail | `error_tail` / `stderr_tail` | Check for crashes, OOM, CUDA errors |
| GPU Peak Memory | `gpu_peak_mem_gb` | Compare to GPU total memory |

## Auto-Recovery Table

Match error pattern, apply auto-fix before escalating:

| Error Pattern | Auto-Fix | Tier |
|--------------|----------|------|
| `CUDA out of memory` or `oom_kill` | Halve `batch_size`, regenerate SLURM script | 1 |
| `RuntimeError: CUDA error` (not OOM) | Re-submit same script (transient GPU issue) | 1 |
| `DUE TO TIME LIMIT` | Increase `#SBATCH -t` by 50%, regenerate | 1 |
| `NaN` in loss | Reduce `learning_rate` by 10x or tighten `clip_grad_norm` | 1 |
| `KeyError` or `AttributeError` in model code | Code bug — read traceback, fix source, re-run quality gates | 1 |
| `FileNotFoundError` for data paths | Check Data Paths section | 2 |
| Error not matching any pattern above | Unknown Issue Research Protocol | 2 or 3 |

## Verdict Definitions

- **SUCCESS**: All milestone metrics pass. Mark `"passes": true, "status": "passes"`.
- **PARTIAL**: Some pass, some don't. Mark `"status": "partial"`. Log gaps.
- **TIMEOUT**: SLURM wall time hit, metrics promising. Mark `"status": "timeout"`. Recommend re-run.
- **FAILED**: Crash, collapse, divergence, or regression. Mark `"status": "failed"`. Log root cause.
- **AMBIGUOUS**: Borderline or unknown pattern. Create `decision_needed.md` and STOP.



**d) Hyperparameter Bounds** — agent can adjust within these bounds without approval:

| Parameter | Min | Max | Step |
|-----------|-----|-----|------|
| learning_rate | 1e-06 | 0.001 | 10x |
| batch_size | 4 | 64 | 2x |
| dropout | 0.0 | 0.5 | 0.05 |
| grad_clip_norm | 0.5 | 5.0 | 0.5 |
| num_epochs | 10 | 80 | 10 |
| weight_decay | 0 | 0.1 | 10x |

# SLURM Job Workflow

```
Single-session direct submission (Claude Code on login node):

  1. Implement experiment code
  2. Run quality gates (syntax, smoke test, pytest)
  3. Generate SLURM script via generate_slurm_script.py
  4. Submit: sbatch --parsable scripts/exp-XXX.sh -> capture JOBID
  5. Poll: squeue -j JOBID every 60s until job disappears
  6. Read: open slurm-JOBID.out directly, extract metrics
  7. Analyze: apply decision tables to extracted metrics
  8. Verdict: update experiments-plan.json status
  9. Next: select next experiment, go to step 1
```

```
Direct execution (Claude Code on compute node):

  1. Implement experiment code
  2. Run quality gates (syntax, smoke test, pytest)
  3. Run training directly: python $MODEL_FILE --num_epochs N --batch_size B &
  4. Monitor: nvidia-smi (2-3 samples during training)
  5. Wait for training to complete
  6. Collect results: python scripts/collect_results.py ...
  7. Analyze: apply decision tables + GPU utilization table
  8. Verdict: update experiments-plan.json status
  9. Next: select next experiment, go to step 1
```

## GPU Utilization Monitoring

When running directly on a compute node (not via SLURM), check GPU utilization once after training stabilizes (a few epochs in). The goal is awareness — avoid obvious waste, not GPU optimization.

### How to Check

Run once during training:

    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader

Also check `gpu_peak_mem_gb` in the result JSON after training completes.

### What to Log

Record in progress.txt alongside other experiment results:

    [GPU] Peak mem: X.XGB / Y.YGB (Z%), compute util: ~W%

### When to Act

Only flag GPU usage if it is **obviously wasteful** — e.g., using < 10% of available memory on a large GPU. In that case, note it in progress.txt and consider a larger batch_size for the next run. Do NOT interrupt or restart a running experiment to optimize GPU usage.

---

## Critical Files

| File | Purpose | When to Edit |
|------|---------|--------------|
| `problem/model.py` | Model + training | Most experiments |
| `experiments-plan.json` | Experiment tracking | Update passes and status |
| `progress.txt` | Session logs | Every session |
| `results/EXP-XXX_JOBID.json` | Collected training results | Read -> analyze -> decide |
| `scripts/generate_slurm_script.py` | SLURM script generator | When changing HPC config |



# Quality Gates (Must Pass Before Commit)

```bash
# Resolve model file: experiment-specific if set, else project default
MODEL_FILE="${EXP_MODEL_FILE:-problem/model.py}"
python -m py_compile $MODEL_FILE                         # Syntax check
python $MODEL_FILE --num_epochs 1 --batch_size 4                   # Smoke test
python -m pytest tests/ --tb=short                       # Schema tests
```

## Known Issues

| Severity | Issue | Key Detail |
|----------|-------|------------|
| *(populated during experiment campaign)* | | |

---
