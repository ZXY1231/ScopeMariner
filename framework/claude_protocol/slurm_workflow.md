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
