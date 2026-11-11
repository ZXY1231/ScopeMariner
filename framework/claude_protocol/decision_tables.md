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
