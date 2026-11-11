# LLM-Autonomous ML Framework

A framework in which an LLM coding agent (Claude Code) sets up a machine-learning problem for imaging data, designs a model and runs an autonomous experiment loop: implement, test, train (locally or through SLURM), analyse the results, decide what to try next.

You describe the problem; the agent works from a protocol file (`CLAUDE.md`), a set of skills (`.claude/skills/`), model templates and helper scripts. All configuration lives in one file, `problem/problem_definition.yaml`.

## Requirements

- Python 3.9+ and Git
- [Claude Code](https://docs.claude.com/en/docs/claude-code) CLI
- Python packages: `pip install -r requirements.txt` (install PyTorch for your own CUDA version first)
- A GPU workstation or a SLURM cluster for training (CPU works for smoke tests)

## Quick start

```bash
git clone <this-repo-url>
cd <repo-name>
pip install -r requirements.txt
python -m pytest tests --tb=short     # sanity check of the blank template
claude                                 # start Claude Code in the repo root
```

Then run the skills in this order inside Claude Code:

| Step | Skill | What it does |
|------|-------|--------------|
| 1 | `/setup-problem` | Turns your problem description into `problem/problem_definition.yaml`, `CLAUDE.md` and `experiments-plan.json` |
| 2 | `/generate-data` (optional) | Generates synthetic training data when you have no dataset yet |
| 3 | `/design-model` | Writes the model file(s) in `problem/` from the problem analysis or from a published method |
| 4 | `/autoloop` | Configures and runs the autonomous experiment loop |

`/fresh-start` resets the repository to the blank template for a new problem.

If you use your own data, point `TRAIN_H5_PATH` and `VAL_H5_PATH` at your HDF5 files. For a SLURM cluster, fill the `slurm` section of `problem/problem_definition.yaml` with your own partition, QoS, GPU type and environment-activation commands; nothing is preset. A setup without the agent is also available (`python framework/setup_project.py`); see [QUICKSTART.md](QUICKSTART.md).

## Layout

```
.claude/skills/            Skills: setup-problem, generate-data, design-model, autoloop, fresh-start
framework/
  claude_protocol/         Protocol fragments + assemble_claude_md.py (generates CLAUDE.md)
  templates/               Model starting points (segmentation, detection, classification, regression)
                           and an example problem_definition.example.yaml
  data_generation/         HDF5 dataset validator
  setup_project.py         Setup wizard (alternative to /setup-problem)
problem/
  problem_definition.yaml  The single configuration file (blank template)
  models/                  Per-experiment model files written by /design-model
scripts/
  generate_slurm_script.py SLURM script generator (reads the YAML)
  collect_results.py       Training log -> results/EXP-XXX_JOBID.json
  notify.py                Optional e-mail notification (see .notify.conf.example)
tests/                     Quality-gate tests (pytest)
CLAUDE.md                  Agent protocol, generated from framework/ + the YAML
experiments-plan.json      Experiment plan (blank until setup)
progress.txt               Session log written by the agent
experiment_log.md          Autoloop memory (blank until /autoloop)
results/                   Collected results
```

## Safety

The agent edits code, runs training, makes git commits and can submit cluster jobs without asking at each step. No Claude Code settings file is shipped: you configure your own permissions (for example in `.claude/settings.local.json`) and decide what the agent may run. Work in a dedicated clone or branch, and keep credentials out of the repository (`.notify.conf` is git-ignored).

## Licence

The licence is to be decided by the copyright holder; see [LICENSE](LICENSE).
