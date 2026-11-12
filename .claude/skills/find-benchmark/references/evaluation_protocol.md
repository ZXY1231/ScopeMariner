# Evaluation Protocol for Benchmark Candidates

Apply this protocol to each candidate found in Phase 1 of SKILL.md.

Authoritative criteria definitions live in `config/criteria.yaml`. This file is the *procedure* that applies them.

---

## Step 1 — Extract Candidate Facts

For each candidate, fill in the following minimum record. Most of this comes from the paper abstract + dataset page; use WebFetch on the paper if needed.

```
name:            <short name of the dataset>
paper_title:     <full title>
paper_url:       <DOI or arXiv link>
dataset_url:     <download URL or "pip install ..." command>
data_format:     <e.g., "HDF5 (96x96 RGB)", "PNG + per-instance mask PNGs">
data_size_gb:    <approximate>
signal_type:     <e.g., "histopathology H&E", "fluorescence", "EM", "OCT">
problem_type:    <segmentation | detection | classification | regression | tracking>
pipeline_fit:    <which template best fits: segmentation.py, classification.py, ...>
baseline_metric: <metric name + value, e.g., "AUC=0.963 (DenseNet)">
metric_level:    <pixel | object | image>     # may be inferred from metric type
gt_format:       <semantic mask | instance mask | bbox | label | paired image | trajectory>
split_source:    <paper | challenge | researcher_choice>
eval_code:       <URL or "not released">
pretrained_deps: <"from scratch" | "ImageNet pretrain" | "proprietary">
paper_hardware:  <as reported, e.g., "1x RTX 3090, ~10h">
```

If you cannot fill a field with high confidence after reading the paper + dataset page, flag it `?unknown` and continue. Hard-gate evaluation in Step 2 treats `?unknown` as a soft-fail (escalate to user, not auto-reject).

---

## Step 2 — Hard Gate Check

For each candidate, evaluate the 5 hard gates from `config/criteria.yaml`:

```
data_downloadable    -> PASS | FAIL | ?
dl_baseline          -> PASS | FAIL | ?
metric_level         -> PASS | FAIL | ?
gt_format            -> PASS | FAIL | ?
split_defined        -> PASS | FAIL | ?
```

**FAIL on any gate → reject the candidate.** Record the failing gate(s) and a one-line reason in the rejected list (preserved for audit).

**`?` (unknown) on any gate:** flag the candidate as `borderline`. Include in the shortlist with a yellow-flag note; the user decides.

Practical gate cues:

| Gate | Look for |
|------|----------|
| `data_downloadable` | Direct HTTPS link, Zenodo DOI, HuggingFace dataset, Kaggle, GitHub releases, `pip install` |
| `dl_baseline` | Paper has a Methods section that trains a DL model + Results section with named metric |
| `metric_level` | Phrase like "object-level AP at IoU>=0.5", "image-level AUC", "pixel Dice" |
| `gt_format` | Match between what `data_format` provides and what the method's input layer needs |
| `split_defined` | Paper Table 1 names splits, or challenge has fixed train/val/test releases |

---

## Step 3 — Soft Ranker Scoring (Survivors Only)

For each hard-gate survivor, score each soft ranker on the 0.0 / 0.5 / 1.0 rubric defined in `config/criteria.yaml`:

```
eval_code_published       -> 0.0 | 0.5 | 1.0
from_scratch_reproducible -> 0.0 | 0.5 | 1.0
fits_pipeline_template    -> 0.0 | 0.5 | 1.0
modality_task_novelty     -> 0.0 | 0.5 | 1.0   (vs config.completed_case_studies)
```

Compute:

```
rank_score = sum( score_i * weight_i )   # weights from config
```

The default weights are 0.30 / 0.25 / 0.25 / 0.20 → max `rank_score` is 1.00, min is 0.00.

If `completed_case_studies` in the config is empty, score `modality_task_novelty` as 1.0 for every candidate.

---

## Step 4 — Compute Estimate (Displayed Variable)

For each survivor, estimate single-A100 wall-time using `references/compute_estimator.md`. Attach as displayed metadata. Tag confidence as HIGH / MEDIUM / LOW.

**This estimate does not affect rank.** It is informational only.

---

## Step 5 — Shortlist Output

Sort survivors by `rank_score` descending. Take the top N (default 5; see `config/criteria.yaml > output.shortlist_size`).

Render in two sections:

### 5a. Summary table

Illustrative layout (placeholder names and values):

```
| Rank | Name           | Problem        | Rank Score | Est. A100 (h) | Conf | Modality x Task            |
|------|----------------|----------------|------------|---------------|------|----------------------------|
|  1   | <Dataset A>    | classification |    1.00    |       ~6      | HIGH | histopathology x cls (NEW) |
|  1*  | <Dataset B>    | classification |    1.00    |       ~2      | HIGH | histopathology x cls (NEW) |
|  1*  | <Dataset C>    | tracking       |    1.00    |     ~6-12     |  MED | trajectories x tracking    |
|  4   | <Dataset D>    | segmentation   |    0.90    |      ~12      |  MED | fluorescence x seg         |
| ...  |                |                |            |               |      |                            |
```

Ties at the same `rank_score` share a rank number; mark ties with `*`.

### 5b. Per-candidate detail (one card per shortlist entry)

```
### Rank 1 — <Dataset A>

| Field         | Value                                                |
|---------------|------------------------------------------------------|
| Paper         | <paper title>                                        |
| Dataset URL   | <download URL>                                       |
| Data Format   | HDF5 (96x96 RGB)                                     |
| Baseline      | AUC=0.963 (DenseNet)                                 |
| Pipeline Fit  | classification.py                                    |

**Hard gates:** all PASS.
**Soft rankers:**
  - eval_code_published        1.0  x  0.30  =  0.30
  - from_scratch_reproducible  1.0  x  0.25  =  0.25
  - fits_pipeline_template     1.0  x  0.25  =  0.25
  - modality_task_novelty      1.0  x  0.20  =  0.20
  - rank_score: 1.00

**Compute estimate (A100):** ~6 hours, confidence HIGH.
  Source: paper trains a DenseNet on ~300K 96x96 patches; ~5 epochs typical; throughput
  extrapolated from architecture FLOPs and dataset size.

**Why this benchmark:** both the modality (histopathology) and the task (classification)
are new relative to `completed_case_studies`. Small input size + clean splits give a
short feedback loop.
```

### 5c. Rejected list

```
| Name                    | Failed Gate(s) | Reason                                             |
|-------------------------|----------------|----------------------------------------------------|
| <Dataset E>             | gt_format      | Masks are semantic; paper trained on instance masks. |
| <Dataset F>             | dl_baseline    | Benchmark survey paper; no single method to reproduce. |
```

---

## Step 6 — Recommendation

Pick the top non-tied candidate (or, among a tied cluster, the one with the best diversity story or lowest compute). State the recommendation in one paragraph with the rank-score breakdown and the diversity rationale.

If the shortlist is empty (all rejected), say so plainly and suggest broadening the search.
