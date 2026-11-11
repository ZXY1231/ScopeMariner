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
