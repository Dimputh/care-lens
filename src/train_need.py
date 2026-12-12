"""Primary output: does this person need care in year 2? (predicted from year-1 data)

Outcome USES_CARE_Y2 = any office or outpatient visit, ER visit, hospital stay or prescription fill in year 2.
MEPS records care used, not care needed, so this is the closest measurable proxy for "needs care".
The care-gap risk (src/train_final.py) stays as the secondary output.

Same features (MAIN_FEATURES), household-grouped CV and pipeline as the care-gap model.
Writes:
  artifacts/need_model.joblib, artifacts/need_meta.json
  artifacts/patient_outputs.parquet   one row per person: needs-care prediction (primary) + care-gap risk (secondary)
  reports/results/need_model.md, reports/results/need_model_compare.csv
Usage: python src/train_need.py   (run after src/train_final.py)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import cluster_bootstrap_ci, grouped_cv, metrics, summarize  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402

CANDIDATES = [("lr", {"C": 0.01}), ("lr", {"C": 0.1}), ("lr", {"C": 1.0}), ("lgbm", {})]


def paired_diff_ci(y, p_a, p_b, groups, n=1000, seed=C.SEED):
    """AUROC(a) - AUROC(b) with a household cluster bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = pd.Series(np.arange(len(y))).groupby(inv).apply(np.array).to_list()
    d = []
    for _ in range(n):
        idx = np.concatenate([idx_by_g[i] for i in rng.integers(0, len(uniq), len(uniq))])
        d.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    return float(np.mean(d)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def yes_no(y, p, thr):
    pred = p >= thr
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return {"threshold": round(float(thr), 4),
            "sensitivity": round(tp / int(y.sum()), 4),
            "specificity": round(tn / int((y == 0).sum()), 4),
            "ppv": round(tp / max(int(pred.sum()), 1), 4),
            "npv": round(tn / max(int((~pred).sum()), 1), 4),
            "accuracy": round(float((pred == y).mean()), 4),
            "predicted_yes_pct": round(float(pred.mean()) * 100, 1)}


def main():
    ds = get_dataset(target=C.NEED_TARGET)
    rows, oofs = [], {}
    for name, params in CANDIDATES:
        oof, folds, per_fold = grouped_cv(make_pipeline(name, list(ds.X.columns), **params),
                                          ds.X, ds.y, ds.groups, ds.weights)
        key = f"{name} {params}" if params else name
        oofs[key] = (oof, folds, per_fold, name, params)
        rows.append({"config": key, **summarize(per_fold)})
    compare = pd.DataFrame(rows).sort_values("auroc", ascending=False)

    # Prefer LR (calibrated, explainable, same family as the care-gap model) unless another model is
    # significantly better (paired bootstrap CI excludes 0).
    best_lr = compare[compare.config.str.startswith("lr")].iloc[0].config
    best_any = compare.iloc[0].config
    chosen, diff = best_lr, None
    if best_any != best_lr:
        diff = paired_diff_ci(ds.y, oofs[best_any][0], oofs[best_lr][0], ds.groups)
        if diff[1] > 0:
            chosen = best_any
    oof, folds, per_fold, name, params = oofs[chosen]

    # Cross-panel generalization (train one panel, test the other)
    cross = {}
    for tr_p, te_p in [(24, 25), (25, 24)]:
        tr, te = get_dataset(panel=tr_p, target=C.NEED_TARGET), get_dataset(panel=te_p, target=C.NEED_TARGET)
        m = make_pipeline(name, list(tr.X.columns), **params).fit(tr.X, tr.y)
        cross[f"P{tr_p}->P{te_p}"] = round(roc_auc_score(te.y, m.predict_proba(te.X)[:, 1]), 4)

    # Yes/no cut-off: maximize sensitivity + specificity (Youden J) on out-of-fold predictions
    fpr, tpr, thr = roc_curve(ds.y, oof)
    youden_thr = float(thr[np.argmax(tpr - fpr)])
    lo, hi = cluster_bootstrap_ci(ds.y, oof, ds.groups, n=500)
    pooled = metrics(ds.y, oof)

    pipe = make_pipeline(name, list(ds.X.columns), **params).fit(ds.X, ds.y)
    meta = {
        "output": "primary: needs care in year 2 (used any visit, ER, hospital stay or Rx fill)",
        "target": C.NEED_TARGET, "model": name, "params": params, "features": list(ds.X.columns),
        "cv": {**summarize(per_fold), "pooled_oof": {k: round(v, 4) for k, v in pooled.items()},
               "auroc_95ci_cluster_bootstrap": [round(lo, 4), round(hi, 4)]},
        "cross_panel_auroc": cross,
        "decision_threshold": youden_thr, "threshold_rule": "Youden J on out-of-fold predictions",
        "at_threshold": yes_no(ds.y, oof, youden_thr), "at_0.5": yes_no(ds.y, oof, 0.5),
        "n": int(len(ds)), "positives": int(ds.y.sum()),
        "weighted_rate": round(float(np.average(ds.y, weights=ds.weights)), 4),
        "best_vs_lr_auroc_diff": None if diff is None else {"config": best_any, "diff": round(diff[0], 4),
                                                           "ci": [round(diff[1], 4), round(diff[2], 4)]},
        "cv_scheme": f"StratifiedGroupKFold(n_splits={C.N_FOLDS}, groups=DUID, seed={C.SEED})",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }

    # One table, both outputs per person
    gap = pd.read_parquet(C.ARTIFACTS / "oof_predictions.parquet")
    gap_meta = json.loads((C.ARTIFACTS / "model_meta.json").read_text())
    out = ds.meta[[C.ID, C.GROUP, "PANEL"]].assign(
        needs_care_prob=oof, needs_care=(oof >= youden_thr).astype(int), needs_care_actual=ds.y)
    out = out.merge(gap[[C.ID, "risk", "y"]].rename(columns={"risk": "care_gap_risk", "y": "care_gap_actual"}),
                    on=C.ID, how="left", validate="1:1")
    out["care_gap_eligible"] = (ds.meta["AGEY1X"].to_numpy() >= C.GAP_LIST_MIN_AGE).astype(int)
    out["care_gap_flag"] = ((out.care_gap_risk >= gap_meta["threshold"]) & (out.care_gap_eligible == 1)).astype(int)
    assert out.care_gap_risk.notna().all()

    joblib.dump(pipe, C.ARTIFACTS / "need_model.joblib")
    (C.ARTIFACTS / "need_meta.json").write_text(json.dumps(meta, indent=2))
    out.to_parquet(C.ARTIFACTS / "patient_outputs.parquet", index=False)
    compare.to_csv(C.RESULTS / "need_model_compare.csv", index=False)
    write_report(meta, compare, out)
    print(json.dumps({k: meta[k] for k in ["model", "params", "cv", "cross_panel_auroc", "at_threshold",
                                           "at_0.5", "best_vs_lr_auroc_diff"]}, indent=2))
    print(compare.round(4).to_string(index=False))


def write_report(meta, compare, out):
    a, h = meta["at_threshold"], meta["at_0.5"]
    ct = pd.crosstab(out.needs_care, out.care_gap_flag)
    lines = [
        "# Primary output: needs care in year 2",
        "",
        f"*Generated by `src/train_need.py` on {meta['trained_at']}.*",
        "",
        "**Outcome.** `USES_CARE_Y2` = 1 if the person had any office or outpatient visit, ER visit, hospital stay "
        "or prescription fill in year 2. MEPS records care *used*, not care *needed*, so this is a proxy.",
        f"Rate: {meta['positives']:,} of {meta['n']:,} ({meta['positives'] / meta['n']:.1%}; "
        f"survey-weighted {meta['weighted_rate']:.1%}).",
        "",
        f"**Model.** {meta['model']} {meta['params']} on the same {len(meta['features'])} year-1 features and "
        "household-grouped 5-fold CV as the care-gap model.",
        "",
        "| Metric | Value |", "|---|---|",
        f"| AUROC (mean of folds) | {meta['cv']['auroc']:.3f} (SD {meta['cv']['auroc_sd']:.3f}) |",
        f"| AUROC 95% CI (household bootstrap) | {meta['cv']['auroc_95ci_cluster_bootstrap'][0]:.3f}"
        f"-{meta['cv']['auroc_95ci_cluster_bootstrap'][1]:.3f} |",
        f"| AUPRC | {meta['cv']['auprc']:.3f} |",
        f"| Brier | {meta['cv']['brier']:.3f} |",
        *[f"| Cross-panel AUROC {k} | {v:.3f} |" for k, v in meta["cross_panel_auroc"].items()],
        "",
        "**Yes/no decision.**",
        "",
        "| Cut-off | Sensitivity | Specificity | PPV | NPV | Accuracy | Predicted yes |", "|---|---|---|---|---|---|---|",
        f"| {a['threshold']:.3f} (Youden) | {a['sensitivity']:.3f} | {a['specificity']:.3f} | {a['ppv']:.3f} | "
        f"{a['npv']:.3f} | {a['accuracy']:.3f} | {a['predicted_yes_pct']}% |",
        f"| 0.500 | {h['sensitivity']:.3f} | {h['specificity']:.3f} | {h['ppv']:.3f} | {h['npv']:.3f} | "
        f"{h['accuracy']:.3f} | {h['predicted_yes_pct']}% |",
        "",
        "The Youden cut-off is chosen on the same out-of-fold predictions it is evaluated on, so its numbers are "
        "slightly optimistic.",
        "",
        "**Model comparison (mean fold AUROC).**", "",
        "| Config | AUROC | AUPRC | Brier |", "|---|---|---|---|",
        *[f"| {r.config} | {r.auroc:.4f} | {r.auprc:.4f} | {r.brier:.4f} |" for r in compare.itertuples()],
        "",
        "**Both outputs together** (rows: predicted needs care; columns: flagged for care-gap review, top 15%).", "",
        "| | Gap flag 0 | Gap flag 1 |", "|---|---|---|",
        *[f"| Needs care = {i} | {ct.loc[i].get(0, 0):,} | {ct.loc[i].get(1, 0):,} |" for i in ct.index],
    ]
    (C.RESULTS / "need_model.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
