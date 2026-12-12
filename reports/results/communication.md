# Communication sub-model (Panel 24 only)

> **Refreshed 2026-10-09 on the final pipeline** (signed-log counts; missing indicators only for features missing in >=1%). Re-run numbers differ from the text below by at most 0.005 AUROC and every conclusion is unchanged. Authoritative numbers: the CSV files next to this report (e.g. all-signals LR 0.815, patient_reported + context 0.807, Δ −0.008 (−0.012, −0.003); new cases 0.710 (0.683–0.734)).


*Source: `src/experiments/ablation.py` Part B, run 2026-10-09 on the current foundation (MAIN = 32 features,
P24_FEATURES = 37). Table: `communication_table.csv`.*

## Why this is separate

The five provider-communication items (ADEXPL2, ADLIST2, ADRESP2, ADPRTM2, ADINST2) were fielded only in Panel 24,
year 1. They are also adult self-administered items, asked only of adults who had a provider visit, so about 52%
are missing even within Panel 24. The analysis uses:

- Panel 24: n = 9,483 people, 857 cases (9.0%), with household-grouped 5-fold CV (seed 42) and the same folds for
  every configuration.
- **Communication responders** (at least one of the 5 items answered): n = 4,652 people (477 cases, 3,291
  households). They were evaluated two ways: (i) the Panel-24 models' out-of-fold predictions restricted to
  responders, and (ii) models refit within responders only, using their own folds.
- ΔAUROC is measured against MAIN_FEATURES, with a paired household-cluster bootstrap 95% CI (1,000 resamples).

## Results (pooled out-of-fold AUROC, 95% CI)

| Population | Configuration | LR AUROC | LR Δ vs MAIN (95% CI) | LGBM AUROC | LGBM Δ vs MAIN (95% CI) |
|---|---|---|---|---|---|
| Panel 24, all (n=9,483) | MAIN_FEATURES | 0.807 (0.784–0.828) | ref | 0.802 (0.778–0.824) | ref |
| | MAIN + communication | 0.805 (0.782–0.826) | −0.002 (−0.006, +0.001) | 0.802 (0.777–0.823) | −0.001 (−0.004, +0.003) |
| | communication only | 0.561 (0.538–0.584) | −0.247 (−0.273, −0.219) | 0.551 (0.527–0.573) | −0.252 (−0.279, −0.223) |
| | communication + context | 0.721 (0.701–0.744) | −0.086 (−0.103, −0.071) | 0.709 (0.687–0.733) | −0.093 (−0.110, −0.076) |
| Responders, eval only (n=4,652) | MAIN_FEATURES | 0.794 (0.766–0.818) | ref | 0.795 (0.770–0.819) | ref |
| | MAIN + communication | 0.790 (0.763–0.815) | −0.003 (−0.011, +0.003) | 0.796 (0.771–0.819) | +0.000 (−0.005, +0.006) |
| | communication only | 0.599 (0.572–0.626) | −0.194 (−0.228, −0.161) | 0.577 (0.548–0.606) | −0.218 (−0.251, −0.183) |
| Responders, refit (n=4,652) | MAIN_FEATURES | 0.784 (0.759–0.807) | ref | 0.792 (0.768–0.814) | ref |
| | MAIN + communication | 0.779 (0.754–0.803) | −0.005 (−0.013, +0.004) | 0.793 (0.771–0.816) | +0.001 (−0.004, +0.007) |
| | communication only | 0.591 (0.566–0.620) | −0.193 (−0.224, −0.156) | 0.559 (0.533–0.588) | −0.233 (−0.265, −0.198) |
| | communication + context | 0.676 (0.650–0.702) | −0.107 (−0.133, −0.082) | 0.669 (0.642–0.697) | −0.123 (−0.150, −0.097) |

## Plain conclusion

**Patient-provider communication adds nothing measurable to care-gap prediction in this data.** Adding the five
items to the main model changes AUROC by −0.005 to +0.001 across every population and learner, and every CI
includes 0. That holds even among the adults who actually answered the items. On its own, communication is a weak
predictor: AUROC 0.55–0.60, barely above chance. In the full Panel 24 sample, part of even that small signal is
probably whether the items were answered at all, because the pipeline's missing-value indicators pick up adult
status and having a visit. Among responders, communication-only reaches 0.59–0.60 for LR.

Implications for the project:
- Leaving communication out of the main pooled model, which was forced by Panel 25, costs nothing.
- In this data the project's "four signals" are really three useful ones plus context. The communication signal
  is a pre-registered negative finding and should be reported as one, not dropped quietly.
- Limits: these are MEPS CAHPS-style 4-point items with strong ceiling effects (most people answer "always"), and
  only one panel has them. A null here does not show that communication is irrelevant to access. It shows that
  these survey items do not predict next year's delayed or unaffordable care beyond what the other signals already
  capture.
