# Quick Start Guide

This guide helps you set up the LLM-Autonomous ML Framework for your own microscopy problem in under 10 minutes.

There are two ways to set up a problem:

- **With the agent (recommended):** start `claude` in the repo root and run the skills in order:
  `/setup-problem` -> `/generate-data` (optional, synthetic data) -> `/design-model` -> `/autoloop`.
  `/fresh-start` resets the repo to the blank template.
- **Without the agent:** the setup wizard described in the steps below.

No Claude Code settings file is shipped; configure your own permissions before letting the agent run unattended.

## Prerequisites

- Python 3.9+
- PyTorch (for model training)
- Git
- Claude Code CLI (`npm install -g @anthropic-ai/claude-code`)
- Access to a SLURM cluster with GPUs (for HPC training)

## Step 1: Clone and Set Up

```bash
git clone <this-repo-url>
cd <repo-name>
pip install -r requirements.txt
python framework/setup_project.py
```

The setup wizard will ask you:
- **Project name**: e.g., "Cell Segmentation from Fluorescence Microscopy"
- **Problem type**: `segmentation`, `detection`, `classification`, or `regression`
- **Data format**: HDF5, TIFF, PNG, NPY, or custom
- **SLURM config**: partition, GPU type, time limit (your own cluster's names; leave blank for the cluster default or when training locally)

It generates:
- `problem/problem_definition.yaml` -- your configuration
- `problem/model.py` -- model template for your problem type
- `CLAUDE.md` -- agent protocol (auto-generated)
- `experiments-plan.json` -- experiment plan (auto-generated)

## Step 2: Customize Your Configuration

Edit `problem/problem_definition.yaml`:

1. **Milestones**: Define your success metrics
   ```yaml
   milestones:
     - id: "MS-001"
       title: "Segmentation Quality"
       metrics:
         - { metric: "f1", threshold: ">0.80", required: true }
   ```

2. **Experiments**: Define your experiment campaign
   ```yaml
   experiments:
     - id: "EXP-001"
       title: "Baseline"
       config: { batch_size: 16, num_epochs: 50, learning_rate: 1e-4 }
   ```

3. **Data paths**: Set environment variable names for your data
   ```yaml
   data:
     train_path_env: "TRAIN_H5_PATH"
     val_path_env: "VAL_H5_PATH"
   ```

## Step 3: Regenerate Protocol Files

After editing the YAML, regenerate the derived files:

```bash
python framework/claude_protocol/assemble_claude_md.py \
  --problem problem/problem_definition.yaml \
  --output CLAUDE.md \
  --experiments_json experiments-plan.json
```

## Step 4: Verify

```bash
# Smoke test the model template
python problem/model.py --num_epochs 1 --batch_size 4

# Run schema tests (one test is skipped while the experiment plan is still blank)
python -m pytest tests/ --tb=short

# Generate a test SLURM script
python scripts/generate_slurm_script.py experiments-plan.json --exp_id EXP-001
```

## Step 5: Set Up Data

```bash
export TRAIN_H5_PATH=/path/to/your/train.h5
export VAL_H5_PATH=/path/to/your/val.h5
```

## Step 6: Start the Agent

```bash
claude
```

The agent will follow the protocol in CLAUDE.md:
1. Check for pending decisions
2. Read the experiment plan
3. Select the highest-priority eligible experiment
4. Implement, test, and deploy it

## Step 7: Deploy on HPC (Optional)

Fill the `slurm` section of `problem/problem_definition.yaml` with your own cluster's values
(`partition`, `qos` if required, `gpu_type`, and `env_setup` = the commands that activate your
Python environment on a compute node), then submit experiments directly from the login node:

```bash
# Claude Code handles the full cycle:
# sbatch -> poll squeue -> collect_results.py -> analyze
# No watcher daemons needed.
```

## Problem Types

| Type | Template | Primary Metrics | Use Case |
|------|----------|----------------|----------|
| `segmentation` | U-Net | IoU, Dice/F1 | Cell segmentation, tissue regions |
| `detection` | CNN + detection head | Precision, Recall, F1 | Cell counting, particle finding |
| `classification` | ResNet-style | Accuracy, F1 | Phenotype, disease state |
| `regression` | CNN + regression head | RMSE, R2 | Concentration, intensity prediction |

## Customizing the Model

The model template in `problem/model.py` is a starting point. The LLM agent will evolve it through experiments. You can also:

- Edit `problem/model.py` directly before starting the agent
- Add custom loss functions, data augmentation, or architectures
- The agent respects the single-file convention: keep everything in one file

## Customizing Log Format

If your model prints metrics in a non-standard format, update `log_format` in the YAML:

```yaml
log_format:
  epoch_pattern: 'Epoch\s+(\d+):\s*$'
  metrics:
    - name: "train_loss"
      pattern: 'train_loss:\s*{{N}}'
      fields: ["train_loss"]
    - name: "val_metrics"
      pattern: 'val_iou:\s*{{N}},\s*val_dice:\s*{{N}}'
      fields: ["iou", "dice"]
```

`{{N}}` is replaced with the numeric pattern that handles floats, scientific notation, NaN, and Inf.
