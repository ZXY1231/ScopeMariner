#!/usr/bin/env python3
"""Reset the repo to a clean template state for a fresh experiment.

Removes all experiment-specific artifacts and resets configuration files
to their empty template defaults.

Usage:
    python .claude/skills/fresh-start/scripts/clean_repo.py
    python .claude/skills/fresh-start/scripts/clean_repo.py --verify-only
    python .claude/skills/fresh-start/scripts/clean_repo.py --dry-run
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

# All paths are relative to repo root
# Path: .claude/skills/fresh-start/scripts/clean_repo.py → 5 levels up
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
))))

# ── Template content for reset files ──────────────────────────────────────

PROBLEM_DEFINITION_TEMPLATE = """\
# ============================================================================
# Problem Definition — <Project Name>
# ============================================================================
# Fill this file to configure the autonomous ML pipeline.
# Run /setup-problem to populate it from a research description.
# ============================================================================

project:
  name: ""
  description: ""
  branch: "main"

problem_type: ""

# ---------- Data ----------
data:
  input_description: ""
  input_shape: []
  format: ""
  train_path_env: "TRAIN_H5_PATH"
  val_path_env: "VAL_H5_PATH"

# ---------- Data Generation ----------
data_generation: {}

# ---------- Model ----------
model:
  file: "problem/model.py"
  smoke_test_command: "python problem/model.py --num_epochs 1 --batch_size 4"
  architecture_notes: ""
  loss_components: []

# ---------- Critical Files ----------
critical_files:
  - { file: "problem/model.py",            purpose: "Model + training",              when: "Most experiments" }
  - { file: "experiments-plan.json",        purpose: "Experiment tracking",           when: "Update passes and status" }
  - { file: "progress.txt",                purpose: "Session logs",                   when: "Every session" }
  - { file: "results/EXP-XXX_JOBID.json",  purpose: "Collected training results",    when: "Read -> analyze -> decide" }

# ---------- Milestones ----------
milestones: []

# ---------- Experiments ----------
experiments: []

# ---------- Log Format ----------
log_format:
  epoch_pattern: 'Epoch\\s+(\\d+)(?:\\s+\\[[^\\]]+\\])?\\s*:\\s*$'
  best_model_pattern: 'Saved best model:\\s*(\\S+),\\s*val_loss:\\s*([\\d.]+)'
  metrics:
    - name: "train_loss"
      pattern: 'Train Loss:\\s*{{N}}\\s*\\(MSE:\\s*{{N}}\\)'
      fields: ["train_loss", "train_mse"]
    - name: "val_loss"
      pattern: 'Val Loss:\\s*{{N}}\\s*\\(MSE:\\s*{{N}}\\)'
      fields: ["val_loss", "val_mse"]
    - name: "task_metrics"
      pattern: '\\[TASK\\]\\s*Precision:\\s*{{N}},\\s*Recall:\\s*{{N}},\\s*F1:\\s*{{N}},\\s*RMSE:\\s*{{N}}'
      fields: ["precision", "recall", "f1", "matched_rmse"]
    - name: "lr_grad"
      pattern: 'LR:\\s*{{N}},\\s*GradNorm:\\s*{{N}}'
      fields: ["lr", "grad_norm"]

# ---------- Hyperparameter Bounds ----------
hyperparameter_bounds:
  learning_rate: { min: 1.0e-6, max: 1.0e-3, step: "10x" }
  batch_size:    { min: 4,      max: 64,      step: "2x" }
  dropout:       { min: 0.0,    max: 0.5,     step: 0.05 }
  grad_clip_norm: { min: 0.5,   max: 5.0,     step: 0.5 }
  num_epochs:    { min: 10,     max: 80,      step: 10 }
  weight_decay:  { min: 0,      max: 0.1,     step: "10x" }

# ---------- SLURM Configuration ----------
slurm:
  partition: ""
  gpu_type: ""
  gpu_count: 1
  time_limit: "0-12:00:00"
  mem: "32G"
  cores: 8
  output_base: "logs"

# ---------- CLI Map ----------
cli_map:
  batch_size: "--batch_size"
  num_epochs: "--num_epochs"
  learning_rate: "--learning_rate"

# ---------- Domain Notes ----------
domain_notes: ""

# ---------- Known Issues ----------
known_issues: []
"""

EXPERIMENTS_PLAN_TEMPLATE = """\
{
  "project": "",
  "description": "",
  "milestones": [],
  "experiments": []
}
"""

EXPERIMENT_LOG_TEMPLATE = """\
# Experiment Log

This is the autoloop's memory. Re-read this file EVERY iteration. Never trust conversation context — trust this file.

## Current Best
```
primary (best_f1): (none — baseline pending)
secondary (val_loss): (none)
commit: (none)
iteration: 0
source: (none)
```

## Strategy

Initial strategy: establish baseline, then systematic hyperparameter tuning before architecture changes.

## History (last 25 iterations)

| # | Time | Commit | Change | Budget | best_f1 | val_loss | Delta | Status |
|---|------|--------|--------|--------|---------|----------|-------|--------|

## Insights (from summarization)

No summaries yet. First summarization after iteration 25.
"""

PROGRESS_TEMPLATE = """\
# Progress Log
# This file tracks all session activity, experiment outcomes, and autonomous decisions.

## Codebase Patterns
- Single-file model architecture (problem/model.py)
- Experiments tracked in experiments-plan.json
- SLURM results collected to results/EXP-XXX_JOBID.json
- All autonomous decisions prefixed with [AUTONOMY: ...]
- Quality gates: py_compile, smoke test (1 epoch), pytest

---

## Session Log

"""

# ── Files to reset (path relative to repo root → template content) ────────

RESET_FILES = {
    "problem/problem_definition.yaml": PROBLEM_DEFINITION_TEMPLATE,
    "experiments-plan.json": EXPERIMENTS_PLAN_TEMPLATE,
    "experiment_log.md": EXPERIMENT_LOG_TEMPLATE,
    "progress.txt": PROGRESS_TEMPLATE,
}

# ── Files and directories to remove ───────────────────────────────────────

REMOVE_FILES = [
    "autoloop.md",
    "problem/model.py",
    "problem/simulate_data.py",
    "problem/preprocess.py",
    "run.log",
    "experiment_archive.md",
    "decision_needed.md",
    "session_state.json",
]

REMOVE_DIRS = [
    "data",
    "checkpoints",
]

REMOVE_GLOBS = [
    "best_*_model.pt",
    "*.pt",  # root-level .pt files only
]


def p(path):
    """Resolve a path relative to repo root."""
    return os.path.join(REPO_ROOT, path)


def reset_files(dry_run=False):
    """Reset template files to their default content."""
    for relpath, content in RESET_FILES.items():
        fpath = p(relpath)
        if dry_run:
            print(f"  [dry-run] Would reset: {relpath}")
        else:
            os.makedirs(os.path.dirname(fpath) or ".", exist_ok=True)
            with open(fpath, "w") as f:
                f.write(content)
            print(f"  Reset: {relpath}")


def remove_artifacts(dry_run=False):
    """Remove experiment-specific files and directories."""
    for relpath in REMOVE_FILES:
        fpath = p(relpath)
        if os.path.exists(fpath):
            if dry_run:
                print(f"  [dry-run] Would remove: {relpath}")
            else:
                os.remove(fpath)
                print(f"  Removed: {relpath}")

    for relpath in REMOVE_DIRS:
        dpath = p(relpath)
        if os.path.isdir(dpath):
            if dry_run:
                print(f"  [dry-run] Would remove dir: {relpath}/")
            else:
                shutil.rmtree(dpath)
                print(f"  Removed dir: {relpath}/")

    for pattern in REMOVE_GLOBS:
        matches = glob.glob(p(pattern))
        for fpath in matches:
            relpath = os.path.relpath(fpath, REPO_ROOT)
            if dry_run:
                print(f"  [dry-run] Would remove: {relpath}")
            else:
                os.remove(fpath)
                print(f"  Removed: {relpath}")


def remove_autoloop_tags(dry_run=False):
    """Remove good-* tags created by autoloop iterations."""
    try:
        result = subprocess.run(
            ["git", "tag", "-l", "good-*"],
            capture_output=True, text=True, cwd=REPO_ROOT
        )
        tags = [t.strip() for t in result.stdout.strip().split("\n") if t.strip()]
        if not tags:
            print("  No autoloop tags to remove")
            return
        for tag in tags:
            if dry_run:
                print(f"  [dry-run] Would delete tag: {tag}")
            else:
                subprocess.run(
                    ["git", "tag", "-d", tag],
                    capture_output=True, cwd=REPO_ROOT
                )
                print(f"  Deleted tag: {tag}")
    except Exception as e:
        print(f"  Warning: could not clean tags: {e}")


def regenerate_claude_md(dry_run=False):
    """Regenerate CLAUDE.md from the empty problem template."""
    assembler = p("framework/claude_protocol/assemble_claude_md.py")
    yaml_path = p("problem/problem_definition.yaml")
    claude_md = p("CLAUDE.md")
    exp_json = p("experiments-plan.json")

    if not os.path.exists(assembler):
        print("  Warning: assemble_claude_md.py not found, skipping CLAUDE.md regeneration")
        return

    if dry_run:
        print("  [dry-run] Would regenerate CLAUDE.md")
        return

    result = subprocess.run(
        ["python", assembler, "--problem", yaml_path, "--output", claude_md,
         "--experiments_json", exp_json],
        capture_output=True, text=True, cwd=REPO_ROOT
    )
    if result.returncode == 0:
        print("  Regenerated: CLAUDE.md")
    else:
        print(f"  Warning: CLAUDE.md regeneration failed: {result.stderr}")


def verify(quiet=False):
    """Verify the repo is in a clean template state. Returns True if clean."""
    issues = []

    # Check template files have default content
    for relpath, expected in RESET_FILES.items():
        fpath = p(relpath)
        if not os.path.exists(fpath):
            issues.append(f"Missing: {relpath}")
        else:
            with open(fpath) as f:
                content = f.read()
            # Check key markers of empty state
            if relpath == "problem/problem_definition.yaml" and 'name: ""' not in content:
                issues.append(f"Not reset: {relpath} (still has a project name)")
            elif relpath == "experiments-plan.json" and '"experiments": []' not in content:
                issues.append(f"Not reset: {relpath} (still has experiments)")
            elif relpath == "experiment_log.md" and "baseline pending" not in content:
                issues.append(f"Not reset: {relpath} (still has experiment history)")

    # Check artifacts are gone
    for relpath in REMOVE_FILES:
        if os.path.exists(p(relpath)):
            issues.append(f"Still exists: {relpath}")

    for relpath in REMOVE_DIRS:
        if os.path.isdir(p(relpath)):
            issues.append(f"Still exists: {relpath}/")

    if issues:
        if not quiet:
            print("Verification FAILED:")
            for issue in issues:
                print(f"  - {issue}")
        return False
    else:
        if not quiet:
            print("Verification PASSED: repo is in clean template state")
        return True


def main():
    parser = argparse.ArgumentParser(description="Reset repo to clean template state")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only verify clean state, don't modify anything")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without doing it")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)

    if args.verify_only:
        ok = verify()
        sys.exit(0 if ok else 1)

    print("Resetting repo to clean template state...")
    print()

    print("Step 1: Reset template files")
    reset_files(dry_run=args.dry_run)
    print()

    print("Step 2: Remove experiment artifacts")
    remove_artifacts(dry_run=args.dry_run)
    print()

    print("Step 3: Remove autoloop tags")
    remove_autoloop_tags(dry_run=args.dry_run)
    print()

    print("Step 4: Regenerate CLAUDE.md")
    regenerate_claude_md(dry_run=args.dry_run)
    print()

    if not args.dry_run:
        print("Step 5: Verify")
        ok = verify()
        print()
        if ok:
            print("Fresh start complete. Ready for /setup-problem.")
        else:
            print("Warning: some items couldn't be cleaned. Check messages above.")
    else:
        print("[dry-run] No changes made.")


if __name__ == "__main__":
    main()
