---
name: Metric Alignment Gate
description: Verifies benchmark metrics can be evaluated by the pipeline. Blocks if cross-level substitution detected.
---

# Metric Alignment Gate

Before presenting metrics to the user, verify that every metric from `benchmark.baseline_metrics` can be correctly evaluated by the current pipeline. A metric mismatch — using pixel-level Dice to judge an object-level F1 target — is a silent failure that produces meaningless reproduction results.

This gate produces a **PASS** or **BLOCK** verdict. If BLOCK, the skill **MUST NOT** proceed to model design.

### Step 1: Classify benchmark metrics by semantic level

For each metric name in `benchmark.baseline_metrics`, normalize then look it up in this table:

**Alias normalization** (apply before lookup):
- Strip trailing `_avg`, `_mean`, `_macro`, `_micro`, `_weighted` (e.g., `object_f1_avg` → `object_f1`)
- Convert `AP@50` → `ap_50`, `mAP` → `map`
- Disambiguate bare `F1` or `f1`: check `benchmark.baseline_method` text — if it mentions "detection", "instance segmentation", "object", or "NMS", classify as **object**. If it mentions "classification", classify as **image**. Otherwise classify as **pixel** (default for semantic segmentation pipelines).

**Semantic Level Lookup Table:**

| Semantic Level | Metrics | What It Measures |
|---|---|---|
| **pixel** | `dice`, `iou`, `jaccard`, `pixel_accuracy`, `ssim`, `psnr`, `mse`, `rmse`, `mae`, `pixel_f1` | Per-pixel correctness — every pixel is scored independently |
| **object** | `object_f1`, `detection_f1`, `panoptic_quality`, `average_precision`, `ap`, `ap_50`, `ap_75`, `map`, `counting_accuracy`, `matched_rmse`, `matched_rmse_nm`, `seg_quality`, `det_quality`, `tra`, `det`, `ctc_det`, `ctc_tra` | Per-object correctness — requires instance segmentation, object matching (IoU threshold), Hungarian or greedy assignment |
| **image** | `accuracy`, `auc`, `classification_f1`, `top_k_accuracy`, `balanced_accuracy`, `kappa`, `sensitivity`, `specificity` | Per-image correctness — one label per image |

**If a metric is NOT in the table after normalization**: ASK the user:
> "[metric_name] is not in my known metrics table. What does this metric measure?
> (a) Per-pixel correctness (like Dice)
> (b) Per-object correctness (requires instance segmentation + object matching)
> (c) Per-image correctness (one label per image)"

Record the user's answer and proceed.

Present the classification:
```
Metric Alignment Check
=======================
Benchmark metrics from paper:
  [metric_1] ([value_1]) → classified as [LEVEL]
  [metric_2] ([value_2]) → classified as [LEVEL]
```

### Step 2: Classify pipeline-available metrics

Determine what metrics the current pipeline actually computes. Check these sources in order:

1. **`log_format.metrics`** in `problem/problem_definition.yaml` — the `fields` arrays list every metric name the training loop prints
2. **`milestones[].metrics`** in the same YAML — what metrics the project is already targeting
3. **`problem/model.py`** or model files in `problem/models/` — grep for metric computation code (look for function calls like `compute_f1`, `dice_score`, `matched_rmse`, class names like `PanopticQuality`, `AveragePrecision`)

For each pipeline-available metric, classify it using the same lookup table from Step 1.

Present the pipeline metrics:
```
Pipeline-available metrics:
  [metric_a] → classified as [LEVEL] (source: log_format)
  [metric_b] → classified as [LEVEL] (source: milestones)
```

### Step 3: Cross-level substitution check (HARD BLOCK)

For each metric in `benchmark.baseline_metrics`, check whether the pipeline has a metric **at the same semantic level**.

**PASS condition**: For every benchmark metric at level L, there exists a pipeline metric at level L that measures the same quantity (exact match or known alias at the same level).

**BLOCK condition**: A benchmark metric at level L has no corresponding pipeline metric at level L — only metrics at a different level exist.

**Cross-level substitution is NEVER valid.** It is not an alias, not a proxy, not "close enough." A pixel metric CANNOT stand in for an object metric, and vice versa.

If BLOCKED, print:

```
METRIC ALIGNMENT: BLOCKED
===========================
[benchmark_metric] is a [LEVEL_A]-level metric, but the pipeline only computes
[LEVEL_B]-level metrics. These measure fundamentally different things:

  [LEVEL_A]-level: [explanation]
  [LEVEL_B]-level: [explanation]

[benchmark_metric] requires: [specific requirements]

To unblock:
  1. Add [LEVEL_A]-level evaluation to the pipeline
  2. [Specific actionable guidance — see table below]
  3. Re-run /design-model after the evaluation code is in place
```

**Actionable guidance by gap type:**

| Gap | Guidance |
|---|---|
| Paper: **object**, Pipeline: **pixel** | Add instance segmentation post-processing (connected components for non-touching objects, watershed or Voronoi for touching objects). Add per-object matching (IoU-based Hungarian matching at threshold 0.50, or range 0.50–0.95 for AP). Compute detection F1 / AP from matched object counts. **Pixel Dice is NOT a valid substitute — it cannot detect merged objects.** |
| Paper: **object**, Pipeline: **image** | The pipeline classifies whole images but the paper evaluates per-object detection. Add object detection/segmentation head with NMS and per-object evaluation. |
| Paper: **pixel**, Pipeline: **object** | The pipeline computes object-level metrics but the paper uses pixel-level evaluation. Add pixel-wise evaluation (Dice/IoU over the full mask). Object metrics may pass while pixel boundaries are poor. |
| Paper: **pixel**, Pipeline: **image** | The pipeline classifies whole images but the paper evaluates per-pixel segmentation. Add dense prediction head and pixel-level evaluation. |
| Paper: **image**, Pipeline: **pixel** | The pipeline evaluates pixel segmentation but the paper uses image-level classification. Add image-level aggregation or classification head. |
| Paper: **image**, Pipeline: **object** | The pipeline evaluates per-object detection but the paper uses image-level classification. Add classification evaluation. |

**Do NOT proceed to model design if blocked.** Wait for the user to fix the pipeline evaluation and re-run `/design-model`.

### Step 4: Evaluation protocol verification

If Step 3 passed, verify the evaluation protocol is complete for the metric's semantic level.

**For object-level metrics**, verify ALL of:
- [ ] Post-processing pipeline exists in model.py or evaluation code (connected components, watershed, NMS, etc.)
- [ ] Ground truth format supports instance labels (instance masks, not just binary/semantic masks)
- [ ] Matching protocol is defined (IoU threshold documented, matching algorithm specified)
- [ ] The matching threshold matches the paper (e.g., AP@0.50 vs AP@0.50:0.95)

**For pixel-level metrics**, verify:
- [ ] Output activation is appropriate (sigmoid for binary, softmax for multi-class)
- [ ] Thresholding is applied if needed (e.g., probability → binary mask at 0.5)

**For image-level metrics**, verify:
- [ ] Classification head exists
- [ ] Output dimensionality matches number of classes

If any object-level components are missing, WARN (not block):
```
WARNING: Object-level metric [metric] requires complete evaluation protocol.
Missing components:
  - [x] Post-processing: [found/not found] ([details])
  - [ ] Instance GT format: not verified
  - [x] Matching protocol: IoU threshold = [value]

These must be resolved before EXP-BASELINE can produce valid results.
Proceed to Phase 1? The experiment will be created, but these issues
must be fixed before running.
```

Pixel-level and image-level warnings are informational only.

### Step 5: Common traps reference

Print the relevant traps for the metric levels in use (only rows that apply):

| Symptom | Diagnosis | What to Check |
|---|---|---|
| Pixel Dice high, Object F1 low | Model merges touching objects into single connected regions | Visualize predictions on dense/touching instances. Add watershed or boundary-aware loss. |
| Object AP high, Pixel Dice low | Model finds objects correctly but boundaries are rough or shifted | Check boundary predictions. Add boundary loss or morphological post-processing. |
| Image accuracy high, Per-class F1 poor | Class imbalance — majority class dominates accuracy | Check per-class metrics. Use balanced accuracy or macro F1. |
| Object F1 high at IoU=0.50, low at IoU=0.75+ | Detections are correct but spatially imprecise | Tighten matching threshold. Add localization loss. |
| Pixel metrics plateau early | Model converged on easy regions, ignores hard boundaries | Check loss weighting. Add hard-pixel mining or focal loss. |

### Step 6: Verdict

```
Metric Alignment Gate: PASS
============================
All benchmark metrics have matching-level pipeline metrics.
Evaluation protocol: [complete / warnings noted above]
Proceeding to Phase 1.
```

Or:

```
Metric Alignment Gate: BLOCK
==============================
[N] metric(s) have cross-level mismatches (see above).
Fix the pipeline evaluation and re-run /design-model.
```

If PASS → proceed to Phase 0.6. If BLOCK → **STOP. Do not continue.**
