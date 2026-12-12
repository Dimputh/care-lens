# Signal ablation: does combining the signals beat any single signal?

> **Refreshed 2026-10-21 with LR C=0.01 (the deployed setting).** The text below predates this; the CSV files and reports/results/final_results.md are authoritative (all signals 0.818; all vs patient_reported + context +0.008, CI +0.004 to +0.013; new cases 0.712).

> **Refreshed 2026-10-09 on the final pipeline** (signed-log counts; missing indicators only for features missing in >=1%). Re-run numbers differ from the text below by at most 0.005 AUROC and every conclusion is unchanged. Authoritative numbers: the CSV files next to this report (e.g. all-signals LR 0.815, patient_reported + context 0.807, Δ −0.008 (−0.012, −0.003); new cases 0.710 (0.683–0.734)).


*Source: `src/experiments/ablation.py` (run 2026-10-09 on the foundation with `AGE_CHILD`/`AGE_65PLUS` and child
`HIBPDXY1` = 0; MAIN_FEATURES = 32). Tables: `ablation_table.csv`, `ablation_new_cases.csv`,
`ablation_extra_deltas.csv`; figure: `ablation_auroc.png`; metadata: `ablation_summary.json`. Runtime about 7.3 min.*

## Setup

- Pooled Panels 24 + 25: n = 15,382 people in 7,358 households, with 1,338 year-2 care gaps (8.7%).
- Household-grouped 5-fold CV (StratifiedGroupKFold, seed 42). **Every configuration uses the same folds**; the
  script asserts this.
- Two learners: logistic regression (C = 0.1) and LightGBM (300 trees, learning rate 0.03, 15 leaves,
  min_child_samples 50, row and column subsampling 0.8).
- Signals: medication (6 features), appointments (5), patient_reported (9) and context (12: demographics, SES,
  insurance, HIBPDXY1, AGE_CHILD, AGE_65PLUS). UNABLE1 and RX_FILLS_Y1 are excluded. Communication is
  Panel-24-only, so it is tested separately (see `communication.md`). The pooled ablation therefore has
  **three** behavioural signals.
- "Prior-gap items" = DLAYCA2, AFRDCA2 (in patient_reported), DLAYPM2, AFRDPM2 (in medication), DLAYDN2 and
  AFRDDN2 (in patient_reported). These are last year's delayed or unaffordable care, Rx and dental care.
- ΔAUROC is computed on the pooled out-of-fold predictions. Its 95% CI comes from a **paired household-cluster
  bootstrap**: 1,000 resamples of households, with the same resamples used for every configuration and both
  models.

## Results (pooled out-of-fold AUROC; fold mean ± sd in brackets)

| Configuration | LR AUROC | LR AUPRC | LR ΔAUROC vs all (95% CI) | LGBM AUROC | LGBM AUPRC | LGBM ΔAUROC vs all (95% CI) |
|---|---|---:|---|---|---:|---|
| medication only | 0.641 (0.643±0.016) | 0.234 | −0.174 (−0.194, −0.154) | 0.636 (0.639±0.008) | 0.217 | −0.181 (−0.201, −0.162) |
| appointments only | 0.606 (0.611±0.022) | 0.122 | −0.209 (−0.228, −0.190) | 0.591 (0.594±0.024) | 0.115 | −0.226 (−0.246, −0.205) |
| patient_reported only | 0.783 (0.784±0.013) | 0.359 | −0.031 (−0.041, −0.022) | 0.776 (0.777±0.013) | 0.339 | −0.041 (−0.052, −0.032) |
| medication + context | 0.762 (0.762±0.019) | 0.309 | −0.053 (−0.064, −0.042) | 0.761 (0.761±0.013) | 0.294 | −0.056 (−0.067, −0.045) |
| appointments + context | 0.727 (0.728±0.020) | 0.212 | −0.087 (−0.099, −0.075) | 0.734 (0.735±0.012) | 0.213 | −0.083 (−0.095, −0.070) |
| patient_reported + context | 0.807 (0.808±0.018) | 0.380 | −0.007 (−0.011, −0.003) | 0.806 (0.806±0.013) | 0.376 | −0.011 (−0.017, −0.006) |
| context only | 0.721 (0.722±0.020) | 0.210 | −0.094 (−0.106, −0.081) | 0.721 (0.721±0.009) | 0.203 | −0.096 (−0.108, −0.082) |
| all signals, no context | 0.793 (0.793±0.011) | 0.370 | −0.021 (−0.029, −0.014) | 0.791 (0.791±0.012) | 0.353 | −0.026 (−0.034, −0.018) |
| **all (MAIN_FEATURES)** | **0.814 (0.815±0.017)** | **0.384** | ref | **0.817 (0.817±0.010)** | **0.382** | ref |
| all minus medication | 0.809 (0.809±0.018) | 0.378 | −0.006 (−0.009, −0.003) | 0.809 (0.809±0.011) | 0.374 | −0.009 (−0.013, −0.004) |
| all minus appointments | 0.814 (0.814±0.017) | 0.387 | −0.000 (−0.002, +0.001) | 0.817 (0.818±0.011) | 0.387 | +0.000 (−0.003, +0.003) |
| all minus patient_reported | 0.764 (0.765±0.018) | 0.306 | −0.050 (−0.061, −0.040) | 0.767 (0.768±0.011) | 0.297 | −0.050 (−0.061, −0.039) |
| **all minus prior-gap items** | 0.747 (0.748±0.017) | 0.245 | **−0.067 (−0.078, −0.056)** | 0.752 (0.752±0.009) | 0.247 | **−0.065 (−0.076, −0.054)** |
| prior-gap items only (6) | 0.757 (0.760±0.015) | 0.343 | −0.057 (−0.072, −0.044) | 0.757 (0.762±0.014) | 0.335 | −0.060 (−0.076, −0.047) |
| prior-gap items + context | 0.808 (0.809±0.019) | 0.383 | −0.006 (−0.011, −0.002) | 0.809 (0.809±0.013) | 0.379 | −0.008 (−0.014, −0.003) |

## The "new cases" subgroup (no year-1 gap)

Of the 1,338 year-2 cases, **49.0% (656)** had no delayed or unaffordable medical care or Rx in year 1. With dental
also counted as a year-1 gap, the figure is 35.8%. The year-2 rate is 39.1% for people with a year-1 care/Rx gap
and 4.8% for people without one.

| Subgroup (full model) | n | Cases | Prevalence | LR AUROC (95% CI) | LGBM AUROC (95% CI) |
|---|---:|---:|---:|---|---|
| Everyone | 15,382 | 1,338 | 0.087 | 0.814 (0.797–0.830) | 0.817 (0.801–0.833) |
| **No year-1 care/Rx gap ("new cases")** | 13,639 | 656 | 0.048 | **0.708 (0.681–0.732)** | **0.710 (0.686–0.734)** |
| Had a year-1 care/Rx gap | 1,743 | 682 | 0.391 | 0.669 (0.641–0.695) | 0.665 (0.635–0.694) |
| No year-1 gap of any kind, incl. dental | 12,213 | 479 | 0.039 | 0.677 (0.645–0.706) | 0.677 (0.649–0.706) |

Paired comparisons within the new-cases subgroup (`ablation_extra_deltas.csv`):

| New cases: comparison | LR Δ (95% CI) | LGBM Δ (95% CI) |
|---|---|---|
| all vs all minus prior-gap items | +0.003 (−0.005, +0.011) | +0.001 (−0.008, +0.010) |
| all vs context only | +0.025 (+0.012, +0.038) | +0.029 (+0.015, +0.044) |
| all vs patient_reported + context | +0.000 (−0.004, +0.004) | +0.006 (−0.002, +0.014) |
| all vs prior-gap items + context | +0.013 (+0.005, +0.022) | +0.018 (+0.006, +0.029) |

## Interpretation

1. **Combining helps, but only a little beyond the best single signal.** The full model (LR 0.814, LGBM 0.817)
   beats every single signal on its own and every single signal + context. The paired CIs exclude zero. The
   margin over the strongest single signal + context (patient_reported + context, 0.807/0.806) is small:
   **+0.007 AUROC for LR (CI +0.003 to +0.011) and +0.011 for LGBM (+0.006 to +0.017)**. The AUPRC gain is also
   small (0.380 → 0.384 for LR). Stated honestly: "multi-signal > single signal" is statistically supported, and
   the effect size is about 0.01 AUROC, not a large jump.
2. **The signals are not equally useful.** Patient-reported is the strongest single signal. Removing it costs about
   0.05 AUROC. Medication adds a small, real amount (−0.006 LR / −0.009 LGBM when removed). **Appointments add
   nothing once the other signals are present**: ΔAUROC ≈ 0 with a CI spanning 0 for both learners. On its own,
   appointments is the weakest signal (0.59–0.61). Context (SES, insurance, age) is a large complementary block:
   context alone scores 0.72, and dropping it from all signals costs about 0.02.
3. **Much of the performance is "last year's gap predicts this year's gap".** Removing the 6 prior-gap items drops
   AUROC from 0.814 to 0.747 (Δ −0.067, CI −0.078 to −0.056; LGBM −0.065). Those 6 items + context reach 0.808,
   within 0.006–0.008 of the full model. The remaining behavioural features (utilisation, Rx volume/coverage,
   health status, distress) still add +0.027 (LR) / +0.031 (LGBM) over context alone when the prior-gap items are
   excluded.
4. **For the clinically interesting new cases, discrimination is only moderate (AUROC about 0.71).** The prior-gap
   items cannot help these people by definition: dropping them changes new-case AUROC by +0.003/+0.001, with CIs
   spanning 0. What separates new cases from non-cases is context plus the other behavioural signals, which give
   +0.025 to +0.029 over context alone. Among people who already had a gap, AUROC is 0.67. The headline 0.81 mostly
   reflects the easy split between people with and without a year-1 gap (39% vs 4.8% year-2 rate).
5. **LR and LightGBM tell the same story.** Each difference between learners is ≤ 0.015 AUROC. Every ablation
   conclusion holds for both, so none of these findings depends on the learner.

## Caveats

- All estimates are unweighted (sample-level), not survey-weighted to the US population.
- The CIs cover resampling uncertainty given the fitted out-of-fold predictions. They do not include refit
  variability across different CV splits.
- Communication is excluded from the pooled ablation because it does not exist in Panel 25. See `communication.md`.
- "New case" is defined with year-1 DLAYCA2/AFRDCA2/DLAYPM2/AFRDPM2 (the year-1 analogue of the label). Missing
  values are treated as "no gap" (only 0.3–0.5% missing).
