"""Model selection for CARE-Lens under household-grouped CV.

Stages (run in order; each caches to reports/results/model_cache/ so later stages are cheap):
  nested    nested grouped CV per model: outer = carelens fold_ids (StratifiedGroupKFold 5, seed 42),
            inner = StratifiedGroupKFold(3) on the outer-train part. LR: C grid; RF: small grid;
            LGBM / XGB / CatBoost: Optuna TPE (seed 42) with median pruning.
  tune      re-tune every model on ALL rows with the same inner 3-fold grouped search -> final params
  analysis  comparison table, paired test vs LR, class imbalance, calibration (+ figure),
            cross-panel (P24->P25, P25->P24, params re-tuned on the training panel only),
            within-panel grouped CV, threshold table, decision -> model_selection.md
  report    writes model_selection.md from the saved CSVs
  refresh   prep2 rerun: boosting refit with cached nested params; LR/RF nested + tune; analysis; report
Usage: python src/experiments/model_selection.py [nested|tune|analysis|report|all]
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import (cluster_bootstrap_ci, fold_ids, grouped_cv, metrics,  # noqa: E402
                               summarize, threshold_table)
from carelens.pipeline import make_pipeline  # noqa: E402

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

R = C.RESULTS
# Cache keyed on feature set + preprocessing version, so results from an older foundation are never reused.
PREP_VERSION = "prep2"   # carelens pipeline with signed-log1p counts + >=1%-missing indicators
CACHE = R / "model_cache" / f"features_{len(C.MAIN_FEATURES)}_{PREP_VERSION}"
PREV_CACHE = R / "model_cache" / f"features_{len(C.MAIN_FEATURES)}"   # prep1 run: source of boosting params
BOOSTERS = ("lgbm", "xgb", "catboost")
CACHE.mkdir(parents=True, exist_ok=True)
MODELS = ["lr", "lgbm", "catboost", "xgb", "rf"]
LABEL = {"lr": "Logistic regression", "lgbm": "LightGBM", "catboost": "CatBoost", "xgb": "XGBoost",
         "rf": "Random forest"}
INNER = 3
TRIALS = {"lgbm": 25, "xgb": 20, "catboost": 15}
LR_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
RF_GRID = [dict(n_estimators=400, min_samples_leaf=leaf, max_features=mf, class_weight=cw)
           for leaf in (10, 20, 50) for mf in ("sqrt", 0.3) for cw in (None, "balanced_subsample")]
LR_TIE = 0.005   # decision rule: prefer LR if within this AUROC of the best model


# ----------------------------------------------------------------------------- search spaces
def space(name, t):
    if name == "lgbm":
        return dict(n_estimators=t.suggest_int("n_estimators", 100, 800, step=50),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    num_leaves=t.suggest_int("num_leaves", 4, 48),
                    min_child_samples=t.suggest_int("min_child_samples", 20, 300, log=True),
                    subsample=t.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 20, log=True))
    if name == "xgb":
        return dict(n_estimators=t.suggest_int("n_estimators", 100, 800, step=50),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    max_depth=t.suggest_int("max_depth", 2, 6),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 30, log=True),
                    subsample=t.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-2, 30, log=True))
    if name == "catboost":
        return dict(iterations=t.suggest_int("iterations", 200, 600, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
                    depth=t.suggest_int("depth", 3, 7),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 30, log=True))
    raise ValueError(name)


def inner_splits(X, y, g, seed=C.SEED):
    return list(StratifiedGroupKFold(INNER, shuffle=True, random_state=seed).split(X, y, g))


def inner_score(name, params, X, y, splits, trial=None):
    s = []
    for i, (a, b) in enumerate(splits):
        m = make_pipeline(name, list(X.columns), **params).fit(X.iloc[a], y[a])
        s.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1]))
        if trial is not None:
            trial.report(float(np.mean(s)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(s))


def tune(name, X, y, g, n_trials=None):
    """Inner grouped search on (X, y, g). Returns (best params, best inner AUROC)."""
    X = X.reset_index(drop=True)
    splits = inner_splits(X, y, g)
    if name in ("lr", "rf"):
        grid = [dict(C=c) for c in LR_GRID] if name == "lr" else RF_GRID
        scores = [inner_score(name, p, X, y, splits) for p in grid]
        i = int(np.argmax(scores))
        return dict(grid[i]), scores[i]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8))
    study.optimize(lambda t: inner_score(name, space(name, t), X, y, splits, t),
                   n_trials=n_trials or TRIALS[name])
    return space(name, optuna.trial.FixedTrial(study.best_params)), float(study.best_value)


def fit_predict(name, params, Xtr, ytr, Xte):
    m = make_pipeline(name, list(Xtr.columns), **params).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


# ----------------------------------------------------------------------------- stage: nested
def stage_nested(ds):
    folds = fold_ids(ds.y, ds.groups)
    for name in MODELS:
        if (CACHE / f"nested_{name}.csv").exists():
            print(f"{name}: cached, skipping", flush=True)
            continue
        t0 = time.time()
        oof, rows = np.zeros(len(ds)), []
        for k in range(C.N_FOLDS):
            tr, te = folds != k, folds == k
            params, inner = tune(name, ds.X[tr], ds.y[tr], ds.groups[tr])
            oof[te] = fit_predict(name, params, ds.X[tr], ds.y[tr], ds.X[te])
            rows.append({"model": name, "fold": k, **metrics(ds.y[te], oof[te]),
                         "auroc_weighted": roc_auc_score(ds.y[te], oof[te], sample_weight=ds.weights[te]),
                         "inner_auroc": inner, "params": json.dumps(params)})
            print(f"  {name} fold {k}: outer AUROC {rows[-1]['auroc']:.4f} (inner {inner:.4f}) {params}",
                  flush=True)
        pd.DataFrame(rows).assign(seconds=time.time() - t0).to_csv(CACHE / f"nested_{name}.csv", index=False)
        pd.DataFrame({"oof": oof, "fold": folds}).to_parquet(CACHE / f"nested_oof_{name}.parquet")
        print(f"{name}: nested done in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- stage: refit_boost
def stage_refit_boost(ds):
    """Boosting models: reuse the per-outer-fold hyperparameters found by the earlier nested inner search
    (prep1 pipeline, same folds, same 32 features) and refit/re-score every outer fold with the current
    pipeline. The outer test fold still never influenced any hyperparameter. Full-data params reused too."""
    folds = fold_ids(ds.y, ds.groups)
    for name in BOOSTERS:
        if (CACHE / f"nested_{name}.csv").exists():
            continue
        t0 = time.time()
        prev = pd.read_csv(PREV_CACHE / f"nested_{name}.csv").set_index("fold")
        oof, rows = np.zeros(len(ds)), []
        for k in range(C.N_FOLDS):
            tr, te = folds != k, folds == k
            params = json.loads(prev.loc[k, "params"])
            oof[te] = fit_predict(name, params, ds.X[tr], ds.y[tr], ds.X[te])
            rows.append({"model": name, "fold": k, **metrics(ds.y[te], oof[te]),
                         "auroc_weighted": roc_auc_score(ds.y[te], oof[te], sample_weight=ds.weights[te]),
                         "inner_auroc": float(prev.loc[k, "inner_auroc"]), "params": json.dumps(params)})
        pd.DataFrame(rows).assign(seconds=float(prev["seconds"].iloc[0]) + time.time() - t0).to_csv(
            CACHE / f"nested_{name}.csv", index=False)
        pd.DataFrame({"oof": oof, "fold": folds}).to_parquet(CACHE / f"nested_oof_{name}.parquet")
        print(f"{name}: refit with cached nested params, AUROC {np.mean([r['auroc'] for r in rows]):.4f}", flush=True)
    f = CACHE / "final_params.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    prev = json.loads((PREV_CACHE / "final_params.json").read_text())
    for name in BOOSTERS:
        out.setdefault(name, {**prev[name], "reused_from": "prep1 full-data search"})
    f.write_text(json.dumps(out, indent=2))


# ----------------------------------------------------------------------------- stage: tune
def stage_tune(ds):
    f = CACHE / "final_params.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for name in MODELS:
        if name in out:
            continue
        t0 = time.time()
        params, inner = tune(name, ds.X, ds.y, ds.groups)
        out[name] = {"params": params, "inner_auroc": inner, "seconds": round(time.time() - t0, 1)}
        print(f"{name}: full-data params {params} inner AUROC {inner:.4f} ({time.time() - t0:.0f}s)", flush=True)
        f.write_text(json.dumps(out, indent=2))


# ----------------------------------------------------------------------------- analysis helpers
WEIGHT_KEYS = ("class_weight", "auto_class_weights", "scale_pos_weight")


def unweighted(params):
    return {k: v for k, v in params.items() if k not in WEIGHT_KEYS}


def is_weighted(params):
    return any(params.get(k) is not None for k in WEIGHT_KEYS)


def balanced(name, params, y):
    p = unweighted(params)
    if name in ("lr", "lgbm"):
        p["class_weight"] = "balanced"
    elif name == "rf":
        p["class_weight"] = "balanced_subsample"
    elif name == "catboost":
        p["auto_class_weights"] = "Balanced"
    elif name == "xgb":
        p["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
    return p


def calib_stats(y, p):
    """ECE over 10 quantile bins + calibration intercept/slope (logistic recalibration on logit p)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = np.quantile(p, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
    ece = sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(10) if (idx == b).any())
    lg = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
    return {"ece": float(ece), "calib_slope": float(lr.coef_[0, 0]), "calib_intercept": float(lr.intercept_[0]),
            "mean_pred": float(p.mean()), "observed": float(y.mean())}


def calibrated_cv(name, params, ds, method):
    """Outer grouped CV; inside each outer-train fold, CalibratedClassifierCV with grouped inner splits."""
    folds = fold_ids(ds.y, ds.groups)
    oof, rows = np.zeros(len(ds)), []
    for k in range(C.N_FOLDS):
        tr, te = folds != k, folds == k
        Xtr, ytr = ds.X[tr].reset_index(drop=True), ds.y[tr]
        cal = CalibratedClassifierCV(make_pipeline(name, list(Xtr.columns), **params), method=method,
                                     cv=inner_splits(Xtr, ytr, ds.groups[tr]))
        cal.fit(Xtr, ytr)
        oof[te] = cal.predict_proba(ds.X[te])[:, 1]
        rows.append({"fold": k, **metrics(ds.y[te], oof[te]),
                     "auroc_weighted": roc_auc_score(ds.y[te], oof[te], sample_weight=ds.weights[te])})
    return oof, pd.DataFrame(rows)


def paired_auc_diff(y, pa, pb, groups, n=1000):
    P = np.column_stack([pa, pb])
    lo, hi = cluster_bootstrap_ci(y, P, groups, n=n,
                                  stat=lambda yy, pp: roc_auc_score(yy, pp[:, 0]) - roc_auc_score(yy, pp[:, 1]))
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), lo, hi


def plot_calibration(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    hi = max(max(c["prob_pred"].max(), c["prob_true"].max()) for c in curves) * 1.08
    ax.plot([0, hi], [0, hi], ls="--", lw=1, color="#8a8a8a", label="Perfect calibration")
    for c, col in zip(curves, colors):
        ax.plot(c["prob_pred"], c["prob_true"], "-o", lw=2, ms=6, color=col, mec="white", mew=1.5,
                label=f"{c['label']} (ECE {c['ece']:.3f}, slope {c['slope']:.2f})")
    ax.set_xlim(0, hi), ax.set_ylim(0, hi)
    ax.set_xlabel("Mean predicted risk (10 quantile bins, out-of-fold)", color="#333")
    ax.set_ylabel("Observed care-gap rate", color="#333")
    ax.set_title("Reliability of out-of-fold risk, household-grouped 5-fold CV", fontsize=11, color="#111", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbb")
    ax.tick_params(colors="#555")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def stage_calibration(ds, final, models, std_oof=None):
    """Raw OOF (final params) vs in-fold sigmoid / isotonic calibration; writes CSV + reliability figure.
    The figure shows each model's raw curve, or its isotonic-calibrated curve when raw ECE > 0.05
    (class-weighted models, whose raw risks are inflated)."""
    std_oof = dict(std_oof or {})
    cal_rows, curves = [], []
    for m in models:
        if m not in std_oof:
            std_oof[m], _, _ = grouped_cv(make_pipeline(m, list(ds.X.columns), **final[m]), ds.X, ds.y, ds.groups)
        variants = [("raw", std_oof[m], None)]
        for method in ("sigmoid", "isotonic"):
            oof, pf = calibrated_cv(m, final[m], ds, method)
            variants.append((method, oof, pf))
        raw_ece = calib_stats(ds.y, std_oof[m])["ece"]
        for vname, oof, pf in variants:
            cs = calib_stats(ds.y, oof)
            row = {"model": m, "calibration": vname, "params": json.dumps(final[m]), **cs, **metrics(ds.y, oof)}
            if pf is not None:
                row.update({f"fold_{k}": v for k, v in summarize(pf.drop(columns="prevalence")).items()})
            cal_rows.append(row)
            if (vname == "raw" and raw_ece <= 0.05) or (vname == "isotonic" and raw_ece > 0.05):
                pt, pp = calibration_curve(ds.y, oof, n_bins=10, strategy="quantile")
                tag = "" if vname == "raw" else " (class-weighted) + in-fold isotonic"
                curves.append({"label": f"{LABEL[m]}{tag}", "prob_true": pt, "prob_pred": pp,
                               "ece": cs["ece"], "slope": cs["calib_slope"]})
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(R / "model_calibration.csv", index=False)
    plot_calibration(curves, R / "model_calibration.png")
    print(cal[["model", "calibration", "auroc", "auprc", "brier", "ece", "calib_slope", "calib_intercept"]].round(4).to_string(index=False))


# ----------------------------------------------------------------------------- stage: analysis
def stage_analysis(ds):
    t0 = time.time()
    final = {k: v["params"] for k, v in json.loads((CACHE / "final_params.json").read_text()).items()}
    nested = {m: pd.read_csv(CACHE / f"nested_{m}.csv") for m in MODELS}
    oofs = {m: pd.read_parquet(CACHE / f"nested_oof_{m}.parquet")["oof"].to_numpy() for m in MODELS}

    # 1. comparison table (nested outer folds)
    comp = []
    for m in MODELS:
        s = summarize(nested[m].drop(columns=["model", "params", "inner_auroc", "seconds", "prevalence"]))
        lo, hi = cluster_bootstrap_ci(ds.y, oofs[m], ds.groups, n=1000)
        pooled = metrics(ds.y, oofs[m])
        comp.append({"model": m, "label": LABEL[m], **s,
                     "pooled_oof_auroc": pooled["auroc"], "pooled_auroc_ci_lo": lo, "pooled_auroc_ci_hi": hi,
                     "pooled_oof_auprc": pooled["auprc"],
                     "pooled_weighted_auroc": roc_auc_score(ds.y, oofs[m], sample_weight=ds.weights),
                     "nested_seconds": float(nested[m]["seconds"].iloc[0]),
                     "final_params": json.dumps(final[m])})
    comp = pd.DataFrame(comp).sort_values("auroc", ascending=False).reset_index(drop=True)
    comp.to_csv(R / "model_comparison.csv", index=False)
    pd.concat(nested.values()).to_csv(R / "model_nested_folds.csv", index=False)
    print(comp[["model", "auroc", "auroc_sd", "auprc", "brier", "auroc_weighted"]].round(4).to_string(index=False))

    best = comp.model.iloc[0]
    best_alt = comp[comp.model != "lr"].model.iloc[0]          # best non-LR model
    gap = float(comp.set_index("model").auroc[best_alt] - comp.set_index("model").auroc["lr"])
    chosen = "lr" if (best == "lr" or gap <= LR_TIE) else best_alt
    top2 = list(comp.model.iloc[:2])
    print("best", best, "best non-LR", best_alt, "gap", round(gap, 4), "chosen", chosen)

    # 2. paired comparison best non-LR vs LR (same outer folds)
    fa, fl = nested[best_alt].set_index("fold"), nested["lr"].set_index("fold")
    d = (fa[["auroc", "auprc", "brier"]] - fl[["auroc", "auprc", "brier"]]).add_suffix("_diff").reset_index()
    diff, lo, hi = paired_auc_diff(ds.y, oofs[best_alt], oofs["lr"], ds.groups)
    paired = {"model": best_alt, "vs": "lr", "folds_better": int((d.auroc_diff > 0).sum()),
              "mean_fold_auroc_diff": float(d.auroc_diff.mean()), "sd_fold_auroc_diff": float(d.auroc_diff.std()),
              "pooled_oof_auroc_diff": float(diff), "boot_ci_lo": lo, "boot_ci_hi": hi}
    d.to_csv(R / "model_paired_folds.csv", index=False)
    print(d.round(4).to_string(index=False)); print(paired)

    # 3. class imbalance for top-2 models (final params, fixed; outer grouped CV)
    imb, std_oof = [], {}
    for m in top2:
        for wname, params in [("none", unweighted(final[m])), ("balanced", balanced(m, final[m], ds.y))]:
            oof, _, pf = grouped_cv(make_pipeline(m, list(ds.X.columns), **params), ds.X, ds.y, ds.groups, ds.weights)
            if (wname == "balanced") == is_weighted(final[m]):
                std_oof[m] = oof   # the variant matching the tuned final params
            imb.append({"model": m, "weighting": wname, **summarize(pf.drop(columns="prevalence")),
                        **calib_stats(ds.y, oof)})
    imb = pd.DataFrame(imb)
    imb.to_csv(R / "model_imbalance.csv", index=False)
    print(imb[["model", "weighting", "auroc", "auprc", "brier", "ece", "calib_slope", "mean_pred"]].round(4).to_string(index=False))

    # 4. calibration: raw vs in-fold isotonic/sigmoid for top-2 + the chosen model
    stage_calibration(ds, final, list(dict.fromkeys(top2 + [chosen])), std_oof)

    # 5a. cross-panel: params re-tuned on the training panel only (no peeking at the test panel)
    gen_models = ["lr"] + [m for m in comp.model if m != "lr"][:2]
    panels = {p: get_dataset(panel=p) for p in (24, 25)}
    cross = []
    for m in gen_models:
        for a, b in [(24, 25), (25, 24)]:
            tr, te = panels[a], panels[b]
            ck = CACHE / f"cross_{m}_{a}to{b}.json"   # per-cell checkpoint (tuning on a panel is the slow part)
            if ck.exists():
                cross.append(json.loads(ck.read_text()))
                continue
            params, inner = tune(m, tr.X, tr.y, tr.groups)
            p = fit_predict(m, params, tr.X, tr.y, te.X)
            lo_, hi_ = cluster_bootstrap_ci(te.y, p, te.groups, n=500)
            cross.append({"model": m, "train_panel": a, "test_panel": b, "n_train": len(tr), "n_test": len(te),
                          "test_prevalence": float(te.y.mean()), **metrics(te.y, p),
                          "auroc_ci_lo": lo_, "auroc_ci_hi": hi_,
                          "auroc_weighted": roc_auc_score(te.y, p, sample_weight=te.weights),
                          "inner_auroc_train_panel": inner, **calib_stats(te.y, p), "params": json.dumps(params)})
            ck.write_text(json.dumps(cross[-1]))
            print(f"  cross {m} {a}->{b}: AUROC {cross[-1]['auroc']:.4f}", flush=True)
    cross = pd.DataFrame(cross).drop(columns=["prevalence"])
    cross.to_csv(R / "model_cross_panel.csv", index=False)

    # 5b. within-panel grouped CV (pooled-tuned final params, fixed)
    per = []
    for m in gen_models:
        for pnl, pds in panels.items():
            oof, _, pf = grouped_cv(make_pipeline(m, list(pds.X.columns), **final[m]), pds.X, pds.y, pds.groups, pds.weights)
            per.append({"model": m, "panel": pnl, "outcome_year": {24: 2020, 25: 2021}[pnl], "n": len(pds),
                        "positives": int(pds.y.sum()), **summarize(pf), "pooled_oof_auroc": roc_auc_score(pds.y, oof)})
    per = pd.DataFrame(per)
    per.to_csv(R / "model_per_panel.csv", index=False)
    print(cross[["model", "train_panel", "test_panel", "auroc", "auprc", "brier", "ece"]].round(4).to_string(index=False))
    print(per[["model", "panel", "auroc", "auroc_sd", "auprc", "brier"]].round(4).to_string(index=False))

    # 6. operating points for the chosen model (standard grouped CV with final params = artifact OOF)
    ch_oof, _, _ = grouped_cv(make_pipeline(chosen, list(ds.X.columns), **final[chosen]), ds.X, ds.y, ds.groups, ds.weights)
    thr = threshold_table(ds.y, ch_oof, flag_rates=(0.05, 0.10, 0.15, 0.20, 0.30)).assign(model=chosen)
    thr["true_positives"] = (thr.sensitivity * ds.y.sum()).round().astype(int)
    thr["flagged_per_1000"] = (thr.flag_rate * 1000).round().astype(int)
    thr["cases_found_per_1000"] = (thr.ppv * thr.flag_rate * 1000).round(1)
    thr["reviews_per_case_found"] = 1 / thr.ppv
    thr.to_csv(R / "model_thresholds.csv", index=False)
    print(thr.round(3).to_string(index=False))

    decision = {"best_model": best, "best_non_lr": best_alt, "gap_vs_lr": gap, "tie_margin": LR_TIE,
                "chosen": chosen, "chosen_params": final[chosen], "paired": paired, "top2": top2,
                "analysis_seconds": round(time.time() - t0, 1)}
    (R / "model_decision.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2))


# ----------------------------------------------------------------------------- stage: report
def _f(x, d=3):
    return f"{x:.{d}f}"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.astype(object).itertuples(index=False):   # object dtype keeps ints as ints
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)


def stage_report(notes=""):
    comp = pd.read_csv(R / "model_comparison.csv")
    dec = json.loads((R / "model_decision.json").read_text())
    imb = pd.read_csv(R / "model_imbalance.csv")
    cal = pd.read_csv(R / "model_calibration.csv")
    cross = pd.read_csv(R / "model_cross_panel.csv")
    per = pd.read_csv(R / "model_per_panel.csv")
    thr = pd.read_csv(R / "model_thresholds.csv")
    pf = pd.read_csv(R / "model_paired_folds.csv")
    timing = json.loads((CACHE / "final_params.json").read_text())

    t1 = pd.DataFrame({
        "Model": comp.label,
        "AUROC (mean ± sd)": [f"{_f(a, 4)} ± {_f(b, 4)}" for a, b in zip(comp.auroc, comp.auroc_sd)],
        "AUPRC": [f"{_f(a, 4)} ± {_f(b, 4)}" for a, b in zip(comp.auprc, comp.auprc_sd)],
        "Brier": [f"{_f(a, 4)} ± {_f(b, 4)}" for a, b in zip(comp.brier, comp.brier_sd)],
        "Weighted AUROC": [f"{_f(a, 4)} ± {_f(b, 4)}" for a, b in zip(comp.auroc_weighted, comp.auroc_weighted_sd)],
        "Pooled OOF AUROC [95% CI]": [f"{_f(a, 4)} [{_f(b)}–{_f(c)}]" for a, b, c in
                                      zip(comp.pooled_oof_auroc, comp.pooled_auroc_ci_lo, comp.pooled_auroc_ci_hi)],
        "Nested runtime (s)": comp.nested_seconds.round(0).astype(int),
    })
    p = dec["paired"]
    t2 = pf.round(4).astype({"fold": int})
    t3 = imb[["model", "weighting", "auroc", "auprc", "brier", "ece", "calib_slope", "mean_pred"]].round(4)
    t4 = cal[["model", "calibration", "auroc", "auprc", "brier", "ece", "calib_slope", "calib_intercept"]].round(4)
    t5 = cross[["model", "train_panel", "test_panel", "auroc", "auroc_ci_lo", "auroc_ci_hi", "auprc", "brier",
                "test_prevalence", "ece", "calib_slope"]].round(4)
    t6 = per[["model", "panel", "outcome_year", "n", "positives", "auroc", "auroc_sd", "auprc", "brier"]].round(4)
    t7 = thr[["flag_rate", "threshold", "flagged", "true_positives", "sensitivity", "ppv", "specificity", "lift",
              "reviews_per_case_found"]].round(3).astype({"flagged": int, "true_positives": int})
    lines = [
        "# CARE-Lens model selection",
        "",
        "Generated by `src/experiments/model_selection.py report`; every number below is read from the CSVs in "
        "`reports/results/` produced by the same script. Outcome: `CARE_GAP_Y2` (8.7% positive), 15,382 persons, "
        f"7,358 households, {len(C.MAIN_FEATURES)} `MAIN_FEATURES` (no communication items; includes the lead's "
        "AGE_CHILD / AGE_65PLUS fix, children's HIBPDXY1 filled with 0).",
        "",
        "## 1. How models were compared",
        "- Outer loop: the project's household-grouped `fold_ids` (StratifiedGroupKFold, 5 folds, seed 42) — the "
        "same folds as the baseline and the model zoo.",
        "- Inner loop (nested): StratifiedGroupKFold(3) on households of the outer-training part only. LR: C grid "
        f"{LR_GRID}. RF: grid over min_samples_leaf × max_features × class_weight (None / balanced_subsample), "
        f"400 trees. LightGBM / XGBoost / CatBoost: Optuna TPE (seed 42) with median pruning, {TRIALS} trials. "
        "The outer test fold never influences any hyperparameter, so the outer metrics are honest estimates of "
        "the whole tuning-plus-fitting procedure.",
        "- Final hyperparameters per model: the same inner search re-run on all rows (used for the imbalance, "
        "calibration, within-panel and threshold analyses and for the final artifact).",
        "- Pipeline version: current carelens preprocessing (signed-log1p counts/income, missing indicators only "
        "for features missing in >=1% of people). LR and RF were fully re-searched under it. For LightGBM / "
        "XGBoost / CatBoost the per-fold hyperparameters from the earlier nested search (same folds, same 32 "
        "features, previous preprocessing) were reused and every outer fold was refit and re-scored with the "
        "current pipeline; tree models are invariant to the monotone log transform, so only the indicator "
        "change affects them.",
        "",
        "## 2. Comparison (nested grouped CV, outer folds)",
        md_table(t1),
        "",
        "Weighted AUROC uses the MEPS `LONGWT` survey weight. The pooled CI is a household cluster bootstrap "
        "(1,000 resamples) of the pooled out-of-fold predictions.",
        "",
        "The lead's 52-configuration model zoo (`reports/results/model_zoo.csv`, same folds) reports RF (balanced) "
        "0.820, stacking 0.820, LR C=0.1 0.813. Those numbers pick the best of 52 configurations on the very folds "
        "they are scored on (no nested tuning), so the top of that list carries a selection optimism; the nested "
        "numbers above are the ones used for the decision. Stacking/voting ensembles matched RF within 0.001 "
        "AUROC in the zoo while being 3–4 models deep, so they were not carried forward.",
        "",
        f"## 3. Paired comparison: {LABEL[p['model']]} vs logistic regression (same outer folds)",
        md_table(t2),
        "",
        f"- {LABEL[p['model']]} beats LR in {p['folds_better']}/5 folds; mean fold-wise AUROC difference "
        f"{_f(p['mean_fold_auroc_diff'], 4)} (sd {_f(p['sd_fold_auroc_diff'], 4)}).",
        f"- Pooled OOF AUROC difference {_f(p['pooled_oof_auroc_diff'], 4)}, paired household cluster-bootstrap "
        f"95% CI [{_f(p['boot_ci_lo'], 4)}, {_f(p['boot_ci_hi'], 4)}].",
        "",
        "## 4. Class imbalance (final params, grouped CV)",
        md_table(t3),
        "",
        "## 5. Calibration (10 quantile bins on OOF; calibrators fit inside each outer-training fold with grouped "
        "inner splits)",
        md_table(t4),
        "",
        "![calibration](model_calibration.png)",
        "",
        "ECE = expected calibration error over 10 quantile bins; slope 1 / intercept 0 = perfect.",
        "",
        "## 6. Generalization",
        "### 6a. Cross-panel (train one panel, test the other; hyperparameters re-tuned on the training panel only)",
        md_table(t5),
        "",
        "Panel 24 outcome year = 2020, Panel 25 outcome year = 2021. Test sets are new people from a different "
        "calendar year (P24→P25 is a true forward-in-time test).",
        "",
        "### 6b. Grouped CV within each panel (pooled final params, fixed)",
        md_table(t6),
        "",
        f"## 7. Operating point ({LABEL[dec['chosen']]}, grouped-CV OOF)",
        md_table(t7),
        "",
        "## 8. Decision",
        f"- Best nested AUROC: {LABEL[dec['best_model']]}; best non-LR: {LABEL[dec['best_non_lr']]}, "
        f"{_f(dec['gap_vs_lr'], 4)} AUROC above LR (tie margin {dec['tie_margin']}).",
        f"- **Chosen: {LABEL[dec['chosen']]}, params {json.dumps(dec['chosen_params'])}.**",
        notes,
        "",
        "## 9. Runtime",
        "Nested CV seconds per model are in the table above; full-data tuning seconds: "
        + ", ".join(f"{LABEL[k]} {v['seconds']}" for k, v in timing.items())
        + f"; analysis stage {dec['analysis_seconds']} s. Thread budget n_jobs/thread_count = 4.",
    ]
    (R / "model_selection.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    ds = get_dataset()
    T = time.time()
    if stage == "refresh":   # after the prep2 foundation change: boosting refit, LR/RF fully re-tuned
        stage_refit_boost(ds)
    if stage in ("nested", "all", "refresh"):
        stage_nested(ds)
    if stage in ("tune", "all", "refresh"):
        stage_tune(ds)
    if stage in ("analysis", "all", "refresh"):
        stage_analysis(ds)
    if stage == "calibration":   # re-run only the calibration block from cached decision/params
        dec = json.loads((R / "model_decision.json").read_text())
        fin = {k: v["params"] for k, v in json.loads((CACHE / "final_params.json").read_text()).items()}
        stage_calibration(ds, fin, list(dict.fromkeys(dec["top2"] + [dec["chosen"]])))
    if stage in ("opcompare", "calibration", "all", "refresh"):   # like-for-like operating points on nested OOF
        rows = []
        for m in ("lr", json.loads((R / "model_decision.json").read_text())["best_non_lr"]):
            o = pd.read_parquet(CACHE / f"nested_oof_{m}.parquet")["oof"].to_numpy()
            t = threshold_table(ds.y, o).assign(model=m)
            t["true_positives"] = (t.sensitivity * ds.y.sum()).round().astype(int)
            rows.append(t)
        pd.concat(rows).to_csv(R / "model_thresholds_nested_compare.csv", index=False)
        print(pd.concat(rows).round(3).to_string(index=False))
    if stage in ("report", "all", "refresh"):
        nf = CACHE / "decision_notes.md"   # senior-judgment rationale, written after reviewing the analysis
        stage_report(nf.read_text(encoding="utf8") if nf.exists() else "")
    print(f"stage {stage} total {time.time() - T:.0f}s")
