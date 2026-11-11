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
