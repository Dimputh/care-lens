"""Age scope: should the review list cover all ages or adults only?

Uses the out-of-fold predictions already saved by the pipeline (no refit of the deployed models):
  artifacts/oof_predictions.parquet   care-gap risk (secondary model)
  artifacts/patient_outputs.parquet   needs-care probability (primary model)
plus AGEY1X from the analytic file.

1. AUROC / AUPRC with household cluster-bootstrap 95% CI for both models in children (<18), 18-64, 65+,
   adults (18+) and all persons.
2. The top-15% care-gap flag (model_meta.json threshold) as deployed vs restricted to adults
   (same number of review slots filled from adults only, and top 15% of adults).
3. Does retraining on adults only improve adult AUROC? Same pipeline (LR C=0.01, MAIN_FEATURES),
   household-grouped 5-fold CV on adults only, compared with the all-ages model's OOF predictions on the
   same adults; paired household bootstrap CI of the difference.

Writes reports/results/age_scope.csv, age_scope.md, age_scope.json.
Usage: python src/experiments/age_scope.py   (after train_final and train_need)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import cluster_bootstrap_ci, grouped_cv  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402

N_BOOT = 1000
GROUPS = [  # name, mask on age
    ("children <18", lambda a: a < 18),
    ("adults 18-64", lambda a: (a >= 18) & (a < 65)),
    ("adults 65+", lambda a: a >= 65),
    ("adults 18+", lambda a: a >= 18),
    ("all ages", lambda a: np.ones(len(a), bool)),
]


def paired_diff(y, p_a, p_b, groups, n=N_BOOT, seed=C.SEED):
    """AUROC(a) - AUROC(b) on the same persons; household cluster bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = pd.Series(np.arange(len(y))).groupby(inv).apply(np.array).to_list()
    d = []
    for _ in range(n):
        idx = np.concatenate([idx_by_g[i] for i in rng.integers(0, len(uniq), len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        d.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    point = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    return float(point), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def flag_stats(y, flag):
    tp = int((flag & (y == 1)).sum())
    return {"flagged": int(flag.sum()), "true_pos": tp, "positives": int(y.sum()),
            "sensitivity": round(tp / max(int(y.sum()), 1), 4), "ppv": round(tp / max(int(flag.sum()), 1), 4)}


def load():
    df = pd.read_parquet(C.DATA_PATH, columns=[C.ID, "AGEY1X"])
    gap = pd.read_parquet(C.ARTIFACTS / "oof_predictions.parquet")[[C.ID, C.GROUP, "y", "risk"]]
    need = pd.read_parquet(C.ARTIFACTS / "patient_outputs.parquet")[[C.ID, "needs_care_prob", "needs_care_actual"]]
    d = gap.merge(need, on=C.ID, validate="1:1").merge(df, on=C.ID, validate="1:1")
    assert len(d) == len(gap) == len(need), "OOF files do not cover the same persons"
    assert d.AGEY1X.notna().all() and (d.AGEY1X >= 0).all(), "missing/negative age"
    return d


def main():
    d = load()
    age = d.AGEY1X.to_numpy()
    models = {"care_gap (secondary)": ("y", "risk"), "needs_care (primary)": ("needs_care_actual", "needs_care_prob")}

    # 1. subgroup performance from saved OOF predictions
    rows = []
    for model, (ycol, pcol) in models.items():
        for gname, fn in GROUPS:
            m = fn(age)
            y, p, g = d.loc[m, ycol].to_numpy(int), d.loc[m, pcol].to_numpy(float), d.loc[m, C.GROUP].to_numpy()
            lo, hi = cluster_bootstrap_ci(y, p, g, n=N_BOOT)
            plo, phi = cluster_bootstrap_ci(y, p, g, stat=average_precision_score, n=N_BOOT)
            rows.append({"section": "subgroup", "model": model, "group": gname, "n": int(m.sum()),
                         "households": int(pd.unique(g).size), "positives": int(y.sum()),
                         "prevalence": round(float(y.mean()), 4),
                         "auroc": round(roc_auc_score(y, p), 4), "auroc_lo": round(lo, 4), "auroc_hi": round(hi, 4),
                         "auprc": round(average_precision_score(y, p), 4), "auprc_lo": round(plo, 4),
                         "auprc_hi": round(phi, 4)})
    sub = pd.DataFrame(rows)

    # 2. top-15% care-gap flag: all ages vs adults only
    meta = json.loads((C.ARTIFACTS / "model_meta.json").read_text())
    thr, rate = meta["threshold"], meta["flag_rate"]
    y, r = d.y.to_numpy(int), d.risk.to_numpy(float)
    adult = age >= 18
    flag_all = r >= thr
    n_slots = int(flag_all.sum())
    # adults-only list with the same number of review slots
    order = np.argsort(-np.where(adult, r, -np.inf), kind="stable")
    flag_adult_slots = np.zeros(len(r), bool)
    flag_adult_slots[order[:n_slots]] = True
    # adults-only list at the same 15% rate among adults
    thr_adult = float(np.quantile(r[adult], 1 - rate))
    flag_adult_rate = adult & (r >= thr_adult)
    flags = [
        ("A. deployed: top 15% of all ages", flag_all),
        ("B. adults only, same number of slots", flag_adult_slots),
        (f"C. adults only, top {rate:.0%} of adults", flag_adult_rate),
    ]
    frows = []
    for name, f in flags:
        frows.append({"section": "flag", "model": "care_gap (secondary)", "group": name,
                      "children_flagged": int((f & ~adult).sum()),
                      "children_tp": int((f & ~adult & (y == 1)).sum()),
                      **{f"all_{k}": v for k, v in flag_stats(y, f).items()},
                      **{f"adult_{k}": v for k, v in flag_stats(y[adult], f[adult]).items()}})
    flag_df = pd.DataFrame(frows)

    # 3. retrain on adults only (same pipeline, grouped CV within adults) vs all-ages model on the same adults
    rrows = []
    for model, target, ycol, pcol in [("care_gap (secondary)", C.TARGET, "y", "risk"),
                                      ("needs_care (primary)", C.NEED_TARGET, "needs_care_actual", "needs_care_prob")]:
        ds = get_dataset(target=target)
        keep = (ds.meta.AGEY1X >= 18).to_numpy()
        X, ya, ga = ds.X[keep].reset_index(drop=True), ds.y[keep], ds.groups[keep]
        oof_adult, _, _ = grouped_cv(make_pipeline("lr", list(X.columns), C=0.01), X, ya, ga)
        ref = d.set_index(C.ID).loc[ds.meta.loc[keep, C.ID].to_numpy()]
        assert (ref[ycol].to_numpy(int) == ya).all()
        p_all = ref[pcol].to_numpy(float)
        diff, lo, hi = paired_diff(ya, oof_adult, p_all, ga)
        rrows.append({"section": "retrain", "model": model, "group": "adults 18+", "n": int(keep.sum()),
                      "auroc_all_ages_model": round(roc_auc_score(ya, p_all), 4),
                      "auroc_adult_only_model": round(roc_auc_score(ya, oof_adult), 4),
                      "auroc_diff": round(diff, 4), "auroc_diff_lo": round(lo, 4), "auroc_diff_hi": round(hi, 4)})
    retrain = pd.DataFrame(rrows)

    out = pd.concat([sub, flag_df, retrain], ignore_index=True)
    out.to_csv(C.RESULTS / "age_scope.csv", index=False)
    rec = recommend(sub, flag_df, retrain)
    summary = {"subgroup": sub.to_dict("records"), "flag": flag_df.to_dict("records"),
               "retrain": retrain.to_dict("records"), "recommendation": rec,
               "flag_threshold": thr, "flag_rate": rate, "n_boot": N_BOOT}
    (C.RESULTS / "age_scope.json").write_text(json.dumps(summary, indent=2))
    write_md(sub, flag_df, retrain, rec, thr)
    print(sub.to_string(index=False))
    print(flag_df.T.to_string())
    print(retrain.to_string(index=False))
    print("\nRecommendation:", rec)


def recommend(sub, flag_df, retrain):
    g = sub[sub.model.str.startswith("care_gap")].set_index("group")
    ch, ad = g.loc["children <18"], g.loc["adults 18+"]
    gap_rt = retrain[retrain.model.str.startswith("care_gap")].iloc[0]
    fa, fb = flag_df.iloc[0], flag_df.iloc[1]
    parts = []
    sep = ch.auroc_hi < ad.auroc_lo
    parts.append(f"Care-gap model: children AUROC {ch.auroc:.3f} ({ch.auroc_lo:.3f}-{ch.auroc_hi:.3f}) vs adults "
                 f"{ad.auroc:.3f} ({ad.auroc_lo:.3f}-{ad.auroc_hi:.3f}); CIs "
                 f"{'do not overlap' if sep else 'overlap'}. Children have {int(ch.positives)} gap cases "
                 f"(prevalence {ch.prevalence:.1%}).")
    parts.append(f"The deployed top-15% list gives {int(fa.children_flagged)} slots to children "
                 f"({int(fa.children_tp)} true gaps); refilling those slots with adults changes adult sensitivity "
                 f"{fa.adult_sensitivity:.3f} -> {fb.adult_sensitivity:.3f} and overall PPV "
                 f"{fa.all_ppv:.3f} -> {fb.all_ppv:.3f}.")
    sig = gap_rt.auroc_diff_lo > 0
    parts.append(f"Retraining on adults only changes adult AUROC by {gap_rt.auroc_diff:+.4f} "
                 f"(95% CI {gap_rt.auroc_diff_lo:+.4f} to {gap_rt.auroc_diff_hi:+.4f}); "
                 f"{'a significant gain' if sig else 'not a significant gain'}.")
    n = sub[sub.model.str.startswith("needs_care")].set_index("group")
    nch = n.loc["children <18"]
    parts.append(f"Needs-care model in children: AUROC {nch.auroc:.3f} ({nch.auroc_lo:.3f}-{nch.auroc_hi:.3f}).")
    list_change = max(abs(fb.adult_sensitivity - fa.adult_sensitivity), abs(fb.all_ppv - fa.all_ppv),
                      abs(fb.all_sensitivity - fa.all_sensitivity))
    model_txt = ("keep one all-ages model (the adult-only refit is not significantly better)" if not sig
                 else "use the adult-only refit for adults (significantly better)")
    if sep and list_change < 0.01:
        parts.append(f"Recommendation: {model_txt}. Show the care-gap review list for adults (18+) only: the "
                     "gap score is not reliable for children, and removing them changes list sensitivity/PPV by "
                     f"less than 1 point (max change {list_change:.4f}). Keep children in the primary needs-care "
                     "output, where discrimination is acceptable.")
    elif sep:
        parts.append(f"Recommendation: {model_txt}. Children's gap scores are clearly less reliable; an adults-only "
                     f"list changes list metrics by up to {list_change:.4f}, so weigh that trade-off explicitly.")
    else:
        parts.append(f"Recommendation: {model_txt} and keep all ages; children's gap AUROC is not clearly worse.")
    return " ".join(parts)


def write_md(sub, flag_df, retrain, rec, thr):
    L = ["# Age scope: all ages vs adults-only review list", "",
         "*Generated by `src/experiments/age_scope.py` from saved out-of-fold predictions "
         "(`artifacts/oof_predictions.parquet`, `artifacts/patient_outputs.parquet`). "
         f"95% CIs: household cluster bootstrap, {N_BOOT} resamples.*", "",
         "## 1. Performance by age group (out-of-fold)", "",
         "| Model | Group | n | Positives | Prevalence | AUROC (95% CI) | AUPRC (95% CI) |",
         "|---|---|---|---|---|---|---|"]
    for r in sub.itertuples():
        L.append(f"| {r.model} | {r.group} | {r.n:,} | {r.positives:,} | {r.prevalence:.1%} | "
                 f"{r.auroc:.3f} ({r.auroc_lo:.3f}-{r.auroc_hi:.3f}) | {r.auprc:.3f} ({r.auprc_lo:.3f}-{r.auprc_hi:.3f}) |")
    L += ["", f"## 2. Care-gap review list (threshold {thr:.4f} = top 15% of all persons)", "",
          "| List | Flagged | Children flagged (true gaps) | Sensitivity, all | PPV, all | "
          "Sensitivity, adults | PPV, adults |", "|---|---|---|---|---|---|---|"]
    for r in flag_df.itertuples():
        L.append(f"| {r.group} | {r.all_flagged:,} | {r.children_flagged:,} ({r.children_tp}) | "
                 f"{r.all_sensitivity:.3f} | {r.all_ppv:.3f} | {r.adult_sensitivity:.3f} | {r.adult_ppv:.3f} |")
    L += ["", "Sensitivity, all = share of all gap cases (any age) caught; restricting to adults gives up every "
          "child case by design.", "",
          "## 3. Retrain on adults only (LR C=0.01, same features, household-grouped 5-fold CV within adults)", "",
          "| Model | Adults n | AUROC, all-ages model | AUROC, adult-only model | Difference (95% CI) |",
          "|---|---|---|---|---|"]
    for r in retrain.itertuples():
        L.append(f"| {r.model} | {r.n:,} | {r.auroc_all_ages_model:.4f} | {r.auroc_adult_only_model:.4f} | "
                 f"{r.auroc_diff:+.4f} ({r.auroc_diff_lo:+.4f} to {r.auroc_diff_hi:+.4f}) |")
    L += ["", "Both columns are out-of-fold predictions for the same adults; the folds differ (all-ages folds vs "
          "adults-only folds), the CI is a paired household bootstrap.", "", "## Recommendation", "", rec, ""]
    (C.RESULTS / "age_scope.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
