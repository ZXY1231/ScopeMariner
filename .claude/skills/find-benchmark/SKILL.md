---
name: find-benchmark
description: >
  Find published imaging/microscopy benchmark datasets with open data to validate the
  ML pipeline. Searches literature for papers with downloadable datasets, evaluates each
  candidate against a tiered criteria framework (5 hard gates + 4 soft rankers + 1 displayed
  compute estimate), and produces a ranked shortlist the user can select from. After
  selection, hands off to /setup-problem for pipeline configuration. Use this skill whenever
  the user mentions "find benchmark", "validate the repo", "published dataset", "open data
  for imaging", "reproduce a paper", "literature search for data", "benchmark dataset",
  "test the pipeline on real data", "find papers with data", or wants to verify the repo's
  capabilities against known results. Also trigger when the user asks "what datasets can I
  test this on", "is there public data for [imaging task]", or "find me a paper to reproduce".
---

# Find Benchmark — Literature & Dataset Search Skill

You are searching for published scientific papers with **open, downloadable datasets** in the **imaging/microscopy** domain. The goal is to find benchmarks the user can run through this repo's autonomous ML pipeline to validate its capabilities against known results.

The repo supports these problem types with ready-made model templates:
- **Segmentation** (U-Net) — pixel-level masks
- **Detection** (grid-based CNN) — bounding boxes / point localization
- **Classification** (ResNet-style) — category prediction
- **Regression** (CNN encoder + FC head) — continuous value prediction
- **Tracking** (no ready-made template; custom model) — particle/object tracking across frames

It also has simulation backends (Brownian dynamics, HOOMD-blue, oxDNA) but for benchmark validation we focus on **real published data**, not simulated data.

## Authoritative Criteria

The tiered criteria framework — what counts as a "good benchmark to reproduce" — lives in two files. Read them when evaluating candidates:

- **`config/criteria.yaml`** — definitions and weights for the 5 hard gates, 4 soft rankers, and the displayed compute estimate. This is the source of truth; do not duplicate criteria text into the SKILL.md prose.
- **`references/evaluation_protocol.md`** — the procedure for applying the criteria to a candidate (gate check → soft scoring → compute estimate → render shortlist).
- **`references/compute_estimator.md`** — how to estimate single-A100 wall-time for the displayed compute column.

When the user updates priorities (different weights, new criterion), edit `config/criteria.yaml`. The skill's behavior will follow.

## Phase 0 — Understand the User's Focus

Before searching, clarify scope. The user may want:
- A **specific subfield** (e.g., fluorescence microscopy denoising, cell tracking, particle localization).
- **Broad coverage** across multiple imaging tasks.
- A **specific paper** they already have in mind.

If the user hasn't specified, ask:

> "I can search broadly across imaging subfields or focus on a specific area. Any preference among: cell segmentation, particle tracking, super-resolution, denoising, fluorescence microscopy, histopathology, OCT, EM, or something else?"

Also ask which (modality, task) combinations the user has already worked on, if any. Record them under `completed_case_studies` in `config/criteria.yaml`; the `modality_task_novelty` ranker scores candidates against that list (it ships empty).

## Phase 1 — Source the Candidate Pool

Use `WebSearch` to find candidates. Run multiple searches in parallel.

### Search Strategy

Run at least 3–4 of these searches (adapt based on user's focus):

```
"fluorescence microscopy" "deep learning" benchmark dataset download
"cell segmentation" challenge dataset open access 2020..2025
"particle tracking" benchmark "ground truth" dataset download
microscopy image denoising dataset "deep learning" published
"super-resolution" microscopy dataset benchmark open
bioimage analysis challenge dataset 2022..2025
single molecule localization microscopy benchmark dataset
"electron microscopy" segmentation dataset open access
```

### Well-Known Benchmark Sources to Check

| Source                              | URL Pattern                | Likely Problem Types          |
|-------------------------------------|----------------------------|-------------------------------|
| Cell Tracking Challenge             | celltrackingchallenge.net  | segmentation, tracking        |
| ISBI Challenges                     | various ISBI workshop pages| segmentation, detection, tracking |
| BioImage Model Zoo                  | bioimage.io                | segmentation, detection, denoising |
| Broad Bioimage Benchmark Collection | broadinstitute.org         | segmentation, classification  |
| EPFL electron microscopy            | cvlab.epfl.ch              | segmentation                  |
| DeepSTORM / SMLM challenge          | various                    | super-resolution, localization|
| Andi Challenge                      | andi-challenge pages       | diffusion classification, tracking |
| Kaggle microscopy competitions      | kaggle.com                 | various                       |

For each search result, fetch the page to extract the candidate facts listed in `references/evaluation_protocol.md` Step 1.

## Phase 2 — Evaluate Each Candidate Against the Criteria

Follow `references/evaluation_protocol.md` end-to-end. The short version:

1. **Extract candidate facts** (paper, URL, format, baseline, GT format, split, hardware, eval code, pretrain deps).
2. **Hard gate check.** Reject any candidate that fails any of the 5 hard gates defined in `config/criteria.yaml`. Record the failed gate + one-line reason for the rejected list.
3. **Soft ranker scoring** on survivors (0.0 / 0.5 / 1.0 rubric per ranker; `rank_score = Σ score_i × weight_i`).
4. **Compute estimate.** Use `references/compute_estimator.md` to attach single-A100 wall-time + confidence tag.

Do not skip the rejected list — it is the audit trail that lets the user trust the filter.

## Phase 3 — Present the Ranked Shortlist

Output three sections in this order:

### 3a. Summary table

```
| Rank | Name | Problem | Rank Score | Est. A100 (h) | Conf | Modality x Task |
|------|------|---------|------------|---------------|------|------------------|
| ...  |      |         |            |               |      |                  |
```

Tied `rank_score` values share a rank number; mark with `*`.

### 3b. Per-candidate detail card

For each shortlist entry, include:
- Standard candidate fields (paper, URL, format, baseline metric, pipeline fit).
- **Hard gates**: PASS verdicts confirmed (one line — survivors are all PASS by construction; this is for auditability).
- **Soft rankers**: per-ranker score × weight breakdown, then the rolled-up `rank_score`.
- **Compute estimate**: value (hours), confidence tag, one-line source/source-math.
- **Why this benchmark**: one paragraph tied to the criteria scores and the modality/task diversity it adds.

### 3c. Rejected list

```
| Name | Failed Gate(s) | Reason |
|------|----------------|--------|
| ...  |                |        |
```

End with a recommendation:

> "I'd recommend starting with **[N]** because: [highest rank_score / best diversity fit / smallest compute footprint]. Which one would you like to set up? I'll hand off to `/setup-problem`."

## Phase 4 — Hand Off to Pipeline Setup

Once the user selects a benchmark:

1. **Download the dataset — only after the user explicitly confirms.** First state the source URL, the approximate size, the licence / terms of use and the target folder (`data/benchmark/`), then ask. If the user declines, or manual steps are needed (login, licence click-through), give download instructions instead and continue once the data is in place.
   ```bash
   mkdir -p data/benchmark
   # Use wget / curl / huggingface-cli for direct downloads
   ```

2. **Summarize the problem** in a format `/setup-problem` can consume:
   ```
   Problem: <title>
   Type: <segmentation/classification/etc.>
   Data: <format, shape, location>
   Goal: reproduce method <X> / propose method for task <Y>
   Metrics: <what to measure, what baselines reported>
   Signal type: <imaging modality>
   Compute estimate (A100): <hours, confidence>
   ```

3. **Trigger `/setup-problem`** with this summary to generate:
   - `problem/problem_definition.yaml`
   - `CLAUDE.md`
   - `experiments-plan.json`

   The model file is written afterwards by `/design-model`. Pass the notes from steps 4-5 along in the summary.

4. If the paper proposes a DL method:
   - Note architecture, loss, training details.
   - Configure EXP-001 as a reproduction of their method.
   - Set milestone thresholds to match or approach reported metrics.

5. If no DL method is proposed (rare — should have failed the `dl_baseline` gate):
   - Propose an architecture based on the problem type.
   - Set milestone thresholds based on reasonable expectations for the problem class.

## Phase 5 — Data Preprocessing Bridge

Published datasets rarely arrive in the exact HDF5 format the pipeline expects. After downloading, assess the gap:

| Published Format                       | Action                                                |
|----------------------------------------|-------------------------------------------------------|
| HDF5 with compatible keys              | Lucky — symlink or copy to `data/train.h5`            |
| TIFF image stack + mask folder         | Write a conversion script: `problem/convert_benchmark.py` |
| PNG/JPG folder with CSV annotations    | Write a conversion script                             |
| NumPy `.npy` / `.npz`                  | Write a conversion script                             |
| Custom/proprietary format              | Check for Python readers (`tifffile`, `bioformats`, etc.) |

The conversion script should read the published format, use the paper's split if provided (otherwise 80/20), write `data/train.h5` and `data/val.h5` with keys matching the model template, and print sample counts + shapes for verification.

## Error Recovery

| Problem | Solution |
|---------|----------|
| All search results are paywalled | Try preprint servers (arXiv, bioRxiv), challenge sites, or GitHub repos with data |
| Dataset link is broken | Check Zenodo, Figshare, or the Wayback Machine for archived copies |
| Data is too large (>50 GB) | Ask user if they want a subset, or look for a smaller version |
| No datasets found for user's field | Broaden the search, suggest adjacent fields, or propose synthetic data via `/generate-data` |
| Paper's method uses a framework not in the repo | Adapt the core architecture idea to PyTorch using the closest template |
| Data format is unreadable | Check for Python libraries (`tifffile`, `nd2reader`, `bioformats_jar`) before giving up |
| Every candidate fails a hard gate | Either the search was too narrow (broaden it) or the criteria are mis-tuned for this user's field (consult `config/criteria.yaml` — never silently relax a gate) |

## Tips for Effective Searching

- **Challenge datasets** are gold — they come with ground truth, baselines, and evaluation protocols (all five hard gates tend to PASS).
- **Zenodo and Figshare** often host supplementary datasets not linked from the paper itself.
- **GitHub repos** accompanying papers frequently include small example datasets — but verify the eval code is present (the `eval_code_published` soft ranker).
- **Preprints on bioRxiv/arXiv** often have more permissive data sharing than published versions.
- "Data available upon request" → check if someone else has since made it public.
- Look for **companion software repos** — they often include test data that serves as a mini-benchmark.
