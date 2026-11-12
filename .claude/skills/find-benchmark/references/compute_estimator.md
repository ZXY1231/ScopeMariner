# A100 Compute Estimator

Estimate the single-A100 wall-time for a full training run of a candidate benchmark's published method. The estimate is a **displayed variable** in the shortlist — never used for filtering or ranking — so it does not need surgical precision. Expected accuracy: ±30–50%. Tag confidence as HIGH / MEDIUM / LOW.

---

## Inputs

From the candidate record (see `evaluation_protocol.md` Step 1):

- **paper_hardware**: as reported by the paper (e.g., "8x V100, 7 days", "1x RTX 3090, ~10h")
- **dataset_size**: number of training samples + per-sample size
- **architecture**: model family + parameter count + input resolution + batch size
- **epochs** or training schedule

---

## Procedure

### Case A — Paper reports explicit hardware + wall-time (HIGH confidence)

Convert reported wall-time to single-A100 wall-time using these rough factors (DL training, mixed-precision typical):

| Reported hardware | Approx. A100 speedup | Single-A100 wall-time formula                                       |
|-------------------|----------------------|----------------------------------------------------------------------|
| V100              | A100 ≈ 1.7×          | `paper_hours * paper_gpu_count / 1.7`                                |
| RTX 2080 Ti       | A100 ≈ 2.0×          | `paper_hours * paper_gpu_count / 2.0`                                |
| RTX 3090          | A100 ≈ 1.5×          | `paper_hours * paper_gpu_count / 1.5`                                |
| RTX 4090          | A100 ≈ 1.2×          | `paper_hours * paper_gpu_count / 1.2`                                |
| RTX 5090          | A100 ≈ 1.1×          | `paper_hours * paper_gpu_count / 1.1`                                |
| A100              | 1.0                  | `paper_hours * paper_gpu_count`                                      |
| A6000             | A100 ≈ 1.1×          | `paper_hours * paper_gpu_count / 1.1`                                |
| H100              | A100 ≈ 0.6×          | `paper_hours * paper_gpu_count * 1.6`                                |
| TPU v3/v4         | hard to translate    | use Case B, tag confidence LOW                                       |
| K80 / older       | A100 ≈ 5×            | `paper_hours * paper_gpu_count / 5`                                  |

The `paper_gpu_count` factor assumes near-linear scaling. For methods that explicitly note communication-bound training (large transformers, many-GPU runs), reduce the multiplier by ~20%.

**Example:** Paper reports "4× V100, 9 hours" → single-A100 ≈ `9 * 4 / 1.7 ≈ 21 hours`. Confidence: HIGH.

### Case B — Paper underspecifies hardware OR wall-time (MEDIUM confidence)

Estimate from architecture + dataset:

1. **Throughput baseline.** Use rough A100 mixed-precision throughput:
   - ResNet-50-class CNN: ~1000–1500 samples/sec at batch size 64, 224×224 input
   - U-Net (256×256): ~200–400 samples/sec at batch size 16
   - 3D U-Net (128³): ~10–30 samples/sec at batch size 2
   - Transformer (ViT-B, 224): ~500–800 samples/sec at batch size 64
   - Mask R-CNN: ~5–15 imgs/sec at batch size 2

2. **Time per epoch.** `epoch_time_sec = dataset_size / throughput_samples_per_sec`

3. **Total time.** `total_hours = epoch_time_sec * epochs / 3600`

4. **Scale for resolution.** Multiply by `(actual_resolution / baseline_resolution)^2` when input size deviates significantly from the baseline above.

**Example:** a histopathology patch-classification dataset — 327K samples, 96×96, DenseNet-121-class, ~10 epochs typical.
- Throughput at 96² ≈ 5× faster than 224² baseline → ~6000 samples/sec
- Time/epoch ≈ 327000 / 6000 ≈ 55 sec
- Total ≈ 55 × 10 / 3600 ≈ 0.15 hours per epoch × 10 = 1.5 hours
- Account for HP sweep + data loading + multi-seed runs → coarse estimate ~6 hours. Confidence: HIGH (small + standard architecture).

### Case C — Paper says nothing useful (LOW confidence)

Fallback rule of thumb based on dataset size class + problem type:

| Dataset class                | Segmentation | Classification | Denoising/Regression | Tracking |
|------------------------------|--------------|----------------|----------------------|----------|
| Small  (<1 GB,  <10K images) | 2–8 h        | 1–4 h          | 4–12 h               | 2–8 h    |
| Medium (1–10 GB, 10K–100K)   | 8–24 h       | 4–12 h         | 12–36 h              | 8–24 h   |
| Large  (>10 GB, >100K)       | 24–96 h      | 12–48 h        | 24–96 h              | 24–96 h  |
| 3D / volumetric              | +2–4× above  | n/a            | +2–4× above          | +2–4× above |

Pick the midpoint of the bin. Confidence: LOW.

---

## Confidence Tagging Rules

- **HIGH**: Paper gives explicit hardware + wall-time + epochs; conversion is mechanical (Case A).
- **MEDIUM**: One or two unknowns inferred (Case B with confident architecture/dataset knowledge).
- **LOW**: Multiple unknowns; bin-based estimate only (Case C).

When in doubt, downgrade confidence by one tier — under-confidence is safer than over-confidence for a displayed-only variable.

---

## Output Format

Attach to each shortlist row:

```yaml
compute_estimate_a100:
  value_hours: 36
  confidence: HIGH
  source: >
    Paper reports "4x A100, 9h" -> 9 * 4 / 1.0 = 36 single-A100 hours.
```

The `source` line is brief but explanatory — a reader should be able to spot-check the math without rereading the paper.

---

## Caveats

- This estimate is for **one full training run** following the paper's protocol. It does not include hyperparameter sweeps, ablations, or multi-seed reproductions. Multiply by 3–5× if a campaign needs those.
- For methods using pretrained weights, count only fine-tuning time. Note the pretraining cost separately if the user might need to redo it.
- The estimate is for the **paper's reported configuration**. If the candidate plans to train at a different batch size or precision, recompute.
