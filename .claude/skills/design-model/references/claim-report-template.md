# Comparison Report Template

This template is used by the agent when generating the comparison report for EXP-CLAIM.
The `validate_claim.py` script also generates a version of this report automatically.

## Template

```markdown
# Comparison Report: {{PROJECT_NAME}}

Paper: {{PAPER_TITLE}} ({{PAPER_YEAR}})
Authors: {{PAPER_AUTHORS}}
URL: {{PAPER_URL}}

## Results

| Method | {{PRIMARY_METRIC}} | Seeds |
|--------|---------------------|-------|
| Paper (reported) | {{PUBLISHED_VALUE}} | 1 (as reported) |
| Baseline (our reproduction) | {{BASELINE_MEAN}} +/- {{BASELINE_STD}} | {{NUM_SEEDS}} |
| Ours | {{OURS_MEAN}} +/- {{OURS_STD}} | {{NUM_SEEDS}} |

Improvement: {{IMPROVEMENT}} ({{IMPROVEMENT_PCT}}% relative)
Statistical test: {{TEST_NAME}}
p-value: {{P_VALUE}} (threshold: {{SIG_THRESHOLD}})

**Verdict: {{VERDICT}}**

## Ablation Results

Full model: {{PRIMARY_METRIC}} = {{OURS_MEAN}}
  - {{COMPONENT_1}}: {{PRIMARY_METRIC}} = {{VALUE_1}} (delta: {{DELTA_1}})
  - {{COMPONENT_2}}: {{PRIMARY_METRIC}} = {{VALUE_2}} (delta: {{DELTA_2}})
  - ...

## Reproduction Details

- Architecture: {{BASELINE_METHOD}}
- Data splits: {{DATA_SPLITS}}
- Tolerance: {{TOLERANCE_MODE}} {{TOLERANCE_VALUE}}
- Training seeds: {{SEED_LIST}}
- Hardware: {{HARDWARE}}

## Errors / Warnings

(populated by validate_claim.py if any checks fail)
```

## Verdict Criteria

| Verdict | Requirements |
|---------|-------------|
| CLAIM SUPPORTED (Strong) | Baseline reproduced within tolerance + our method beats it + multi-seed + ablation + p < threshold |
| CLAIM SUPPORTED (Moderate) | Beats published numbers but reproduction was within 2x tolerance, or minor warnings |
| CLAIM NOT SUPPORTED | Significance test fails, or baseline not reproduced, or insufficient seeds |

## File Naming Convention

The agent should save seed results as:
- `results/EXP-CLAIM_baseline_seed_42.json`
- `results/EXP-CLAIM_baseline_seed_123.json`
- `results/EXP-CLAIM_ours_seed_42.json`
- `results/EXP-CLAIM_ours_seed_123.json`
- etc.

Ablation results as:
- `results/EXP-ABLATION_component_loss_change.json`
- `results/EXP-ABLATION_component_architecture.json`
- etc.

The final report is written to:
- `results/claim_report.md`
