"""Explain whatever model is in artifacts/model.joblib (re-runnable after the model is replaced).

    python src/explain_model.py            # full run: all persons, tables, figures, sanity report
    python src/explain_model.py --model PATH --out DIR   # explain another fitted pipeline into DIR (testing)

Writes
    artifacts/shap_values.parquet          DUPERSID + one SHAP column per original feature + base_value
    artifacts/patient_drivers.parquet      top-5 drivers per person (contract: carelens.explain.DRIVER_COLUMNS)
    reports/results/shap_global_importance.csv, shap_signal_importance.csv
    reports/results/shap_global_bar.png, shap_beeswarm.png, shap_signal_importance.png
    reports/results/explain.md             method, sanity checks, spot-checked patients
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from carelens import config as C
from carelens import explain as E
from carelens.data import get_dataset

# reference palette (dataviz skill, light mode)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SIGNAL_COLORS = {"medication": "#2a78d6", "appointments": "#eb6834", "patient_reported": "#1baf7a",
                 "context": "#eda100", "communication": "#e87ba4"}
DIVERGING = ["#1c5cab", "#86b6ef", "#c9c8c4", "#f09a99", "#c13131"]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


UNITS = "log-odds"


def fig_global_bar(gi, path, top=15):
    d = gi.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6.2), facecolor=SURFACE)
    _style(ax)
    bars = ax.barh(range(len(d)), d.mean_abs_shap, color=[SIGNAL_COLORS[s] for s in d.signal], height=0.7,
                   edgecolor=SURFACE, linewidth=2)
    for b, dem in zip(bars, d.demographic):
        if dem:
            b.set_hatch("////")
    ax.set_yticks(range(len(d)), [f"{f}  {lab[:38]}" + ("  [demog.]" if dem else "")
                                  for f, lab, dem in zip(d.feature, d.label, d.demographic)], color=INK,
                  fontsize=8.5)
    for i, v in enumerate(d.mean_abs_shap):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel(f"Mean |SHAP| ({UNITS} of care gap)", color=INK2)
    ax.set_title(f"Global feature importance (top {top})", loc="left", color=INK, fontsize=12, pad=18)
    ax.text(0, 1.008, "Hatched = demographic (in the model; never shown as a patient driver)", transform=ax.transAxes,
            fontsize=8.5, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SIGNAL_COLORS[s]) for s in SIGNAL_COLORS if s in set(gi.signal)]
    ax.legend(handles, [C.SIGNAL_LABELS[s] for s in SIGNAL_COLORS if s in set(gi.signal)], frameon=False,
              loc="lower right", fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_signal(si, path):
    d = si.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2), facecolor=SURFACE)
    _style(ax)
    ax.barh(range(len(d)), d.share, color=[SIGNAL_COLORS[s] for s in d.signal], height=0.6,
            edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(range(len(d)), [C.SIGNAL_LABELS[s] for s in d.signal], color=INK)
    for i, (v, n) in enumerate(zip(d.share, d.n_features)):
        ax.text(v, i, f" {v:.0%}  ({n} features)", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, max(d.share) * 1.3)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of total mean |SHAP| (sum over the signal's features)", color=INK2)
    ax.set_title("Importance by signal", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_beeswarm(shap_df, X, gi, path, top=15, seed=C.SEED):
    """Beeswarm-style strip: x = SHAP, colour = within-feature percentile of the raw value (grey = missing)."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    feats = list(gi.feature.head(top))[::-1]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(8.5, 6.8), facecolor=SURFACE)
    _style(ax)
    ax.axvline(0, color=INK2, lw=0.8)
    for i, f in enumerate(feats):
        s = shap_df[f].to_numpy()
        v = X[f].to_numpy(float)
        miss = np.isnan(v)
        pct = pd.Series(v).rank(pct=True).to_numpy()
        # vertical jitter proportional to local density (cheap beeswarm)
        hist, edges = np.histogram(s, bins=60)
        dens = hist[np.clip(np.digitize(s, edges) - 1, 0, 59)] / max(hist.max(), 1)
        y = i + rng.uniform(-1, 1, len(s)) * 0.38 * np.sqrt(dens)
        ax.scatter(s[miss], y[miss], s=3, color="#8f8e8a", alpha=0.5, lw=0, rasterized=True)
        ax.scatter(s[~miss], y[~miss], s=3, c=pct[~miss], cmap=cmap, vmin=0, vmax=1, alpha=0.7, lw=0,
                   rasterized=True)
    ax.set_yticks(range(len(feats)), feats, color=INK, fontsize=8.5)
    ax.set_xlabel(f"SHAP value ({UNITS}; > 0 raises care-gap risk)", color=INK2)
    ax.set_title(f"Per-person SHAP values, top {top} features", loc="left", color=INK, fontsize=12)
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cb.set_ticks([0, 1], labels=["low", "high"])
    cb.set_label("Feature value (percentile); grey = missing", color=INK2, fontsize=8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def md_table(df, floatfmt=".4f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.ARTIFACTS / "model.joblib"))
    ap.add_argument("--out", default=None, help="write ALL outputs here instead of artifacts/ + reports/results/")
    args = ap.parse_args()
    art = res = C.ARTIFACTS
    res = C.RESULTS
    if args.out:
        art = res = Path(args.out)
        art.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = json.loads((C.ARTIFACTS / "model_meta.json").read_text())
    if args.model != str(C.ARTIFACTS / "model.joblib"):
        meta = {"model": Path(args.model).stem}
    pipe = joblib.load(args.model)
    fitted = list(pipe.named_steps["prep"].feature_names_in_)
    features = list(meta.get("features") or fitted)          # model_meta.json is the source of truth
    if features != fitted:
        raise SystemExit(f"model_meta.json features ({len(features)}) != fitted pipeline features ({len(fitted)}); "
                         "re-save the model and its meta together")
    ds = get_dataset(features)
    X, ids = ds.X, ds.meta[C.ID].to_numpy()
    print(f"model={meta['model']} ({type(pipe.named_steps['model']).__name__}), n={len(X)}, p={len(features)}")

    ex = E.explain_pipeline(pipe, X)
    S = ex.values
    print(f"{ex.method}: {ex.seconds:.1f}s, units={ex.units}")
    global UNITS
    UNITS = ex.units

    # ---- additivity ------------------------------------------------------------------------
    recon = S.sum(axis=1).to_numpy() + ex.base_value
    err = np.abs(recon - ex.model_output)
    rng = np.random.default_rng(C.SEED)
    samp = rng.choice(len(X), 1000, replace=False)
    p_model = pipe.predict_proba(X)[:, 1]
    to_prob = (lambda z: 1 / (1 + np.exp(-z))) if ex.units == "log-odds" else (lambda z: z)
    prob_err = np.abs(to_prob(recon) - p_model) if ex.explains_final_output else np.full(len(X), np.nan)
    add = {"max_abs_err_all": float(err.max()), "mean_abs_err_all": float(err.mean()),
           "max_abs_err_sample1000": float(err[samp].max()),
           "max_abs_err_vs_predict_proba": float(prob_err.max())}
    if not ex.explains_final_output:   # calibrated: SHAP explains the base-model output; check rank agreement
        from scipy.stats import spearmanr
        add["spearman_base_output_vs_final_proba"] = float(spearmanr(ex.model_output, p_model)[0])
    print("additivity:", add)

    # ---- artifacts -------------------------------------------------------------------------
    sv = S.copy()
    sv.insert(0, C.ID, ids)
    sv["base_value"] = ex.base_value
    sv.to_parquet(art / "shap_values.parquet", index=False)

    drivers = E.top_drivers(S, X, ids, k=5)
    drivers.to_parquet(art / "patient_drivers.parquet", index=False)

    # ---- global & signal importance ---------------------------------------------------------
    mabs = S.abs().mean()
    gi = pd.DataFrame({"feature": mabs.index, "label": [C.DESCRIPTIONS[f] for f in mabs.index],
                       "signal": [C.signal_of(f) for f in mabs.index], "mean_abs_shap": mabs.values,
                       "mean_shap": S.mean().values,
                       "corr_value_shap": [X[f].corr(S[f]) if S[f].std() > 0 and X[f].std() > 0 else np.nan
                                           for f in mabs.index]})
    gi = gi.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    gi.insert(0, "rank", np.arange(1, len(gi) + 1))
    gi["share"] = gi.mean_abs_shap / gi.mean_abs_shap.sum()
    gi["demographic"] = gi.feature.isin(E.DEMOGRAPHIC_FEATURES)
    freq = drivers.groupby("feature").agg(n_top5=("DUPERSID", "size"),
                                          n_rank1=("rank", lambda r: int((r == 1).sum())),
                                          pct_raises=("direction", lambda d: float((d == "raises risk").mean())))
    gi = gi.merge(freq, left_on="feature", right_index=True, how="left")
    gi[["n_top5", "n_rank1"]] = gi[["n_top5", "n_rank1"]].fillna(0).astype(int)
    gi["pct_persons_top5"] = gi.n_top5 / len(X)
    gi.to_csv(res / "shap_global_importance.csv", index=False)

    sig_of = {f: C.signal_of(f) for f in features}
    per_person_sig = S.abs().T.groupby(sig_of).sum().T          # person x signal sum |SHAP|
    si = (gi.groupby("signal").agg(sum_mean_abs_shap=("mean_abs_shap", "sum"), n_features=("feature", "size"))
          .reset_index())
    si["share"] = si.sum_mean_abs_shap / si.sum_mean_abs_shap.sum()
    si["mean_abs_per_feature"] = si.sum_mean_abs_shap / si.n_features
    si["pct_top1_driver"] = si.signal.map(drivers[drivers["rank"] == 1].signal.value_counts(normalize=True)).fillna(0)
    si["pct_in_top5_drivers"] = si.signal.map(drivers.signal.value_counts(normalize=True)).fillna(0)
    si["signal_label"] = si.signal.map(C.SIGNAL_LABELS)
    si = si.sort_values("share", ascending=False).reset_index(drop=True)
    si.to_csv(res / "shap_signal_importance.csv", index=False)

    fig_global_bar(gi, res / "shap_global_bar.png")
    fig_beeswarm(S, X, gi, res / "shap_beeswarm.png")
    fig_signal(si, res / "shap_signal_importance.png")

    # ---- contract checks --------------------------------------------------------------------
    checks = {
        "persons": int(drivers[C.ID].nunique()),
        "rows": len(drivers),
        "columns_ok": list(drivers.columns) == E.DRIVER_COLUMNS,
        "ranks_1_to_5_each": bool((drivers.groupby(C.ID)["rank"].apply(lambda r: sorted(r) == [1, 2, 3, 4, 5])).all()),
        "abs_shap_non_increasing": bool((drivers.assign(a=drivers.shap.abs()).groupby(C.ID).a
                                         .apply(lambda a: (np.diff(a.to_numpy()) <= 1e-12).all())).all()),
        "direction_matches_sign": bool(((drivers.shap > 0) == (drivers.direction == "raises risk")).all()),
        "signals_valid": bool(drivers.signal.isin(list(C.SIGNAL_LABELS)).all()),
        "value_text_nonempty": bool(drivers.value_text.str.len().gt(0).all()),
        "no_code_fallback_text": int(drivers.value_text.str.contains(": code ").sum()),
        "missing_values_in_drivers": int(drivers.value_raw.isna().sum()),
        "no_demographic_drivers": not bool(drivers.feature.isin(E.DEMOGRAPHIC_FEATURES).any()),
        "demographic_total_matches": bool(np.allclose(
            drivers.groupby(C.ID).demographic_shap_total.first().reindex(ids).to_numpy(),
            S[[f for f in features if f in E.DEMOGRAPHIC_FEATURES]].sum(axis=1).to_numpy())),
    }
    print("contract:", checks)

    # ---- spot checks ------------------------------------------------------------------------
    order = np.argsort(-p_model)
    picks = [("High risk #1", order[0]), ("High risk #2", order[1]),
             ("High risk (90th pct)", order[int(0.10 * len(order))]),
             ("Low risk (10th pct)", order[int(0.90 * len(order))]), ("Lowest risk", order[-1])]
    spot = []
    for tag, i in picks:
        pid = ids[i]
        d = drivers[drivers[C.ID] == pid]
        lines = [f"**{tag}** - DUPERSID {pid}, predicted risk {p_model[i]:.1%}, y={ds.y[i]} "
                 f"(margin {ex.model_output[i]:+.2f} = base {ex.base_value:+.2f} + sum SHAP {S.iloc[i].sum():+.2f})"]
        for _, r in d.iterrows():
            lines.append(f"  {r['rank']}. [{C.SIGNAL_LABELS[r.signal]}] "
                         f"{E.driver_sentence(r.feature, r.value_raw, r.direction)} (SHAP {r.shap:+.3f})")
        lines.append(f"  (demographics excluded from drivers; their total SHAP {d.demographic_shap_total.iloc[0]:+.3f})")
        spot.append("\n".join(lines))
        print("\n".join(lines))

    # ---- missing-value effects (rare missing indicators can carry large, unstable SHAP) -------
    mrows = []
    for f in features:
        m = X[f].isna().to_numpy()
        if m.any():
            mrows.append({"feature": f, "n_missing": int(m.sum()), "pct_missing": 100 * m.mean(),
                          "y_rate_missing": float(ds.y[m].mean()), "y_rate_observed": float(ds.y[~m].mean()),
                          "mean_shap_missing": float(S[f][m].mean()), "mean_shap_observed": float(S[f][~m].mean()),
                          "n_top5_as_missing": int(((drivers.feature == f) & drivers.value_raw.isna()).sum())})
    miss = pd.DataFrame(mrows).sort_values("n_missing")
    miss.to_csv(res / "explain_missing_effects.csv", index=False)
    flagged = miss[(miss.pct_missing < 1) & (miss.mean_shap_missing.abs() > 0.5)]

    runtime = time.time() - t0
    (art / "explain_meta.json").write_text(json.dumps({
        "model_class": type(pipe.named_steps["model"]).__name__, "method": ex.method, "units": ex.units,
        "base_value": ex.base_value, "explains_final_output": ex.explains_final_output, "notes": ex.notes,
        "additivity": add, "contract_checks": checks, "shap_seconds": round(ex.seconds, 1),
        "total_seconds": round(runtime, 1), "n": len(X), "features": features,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2, default=str))
    top10 = gi.head(10)[["rank", "feature", "label", "signal", "demographic", "mean_abs_shap", "corr_value_shap"]]
    dfreq = (gi[~gi.demographic].sort_values("n_top5", ascending=False)
             [["feature", "label", "n_top5", "pct_persons_top5", "n_rank1", "pct_raises"]])
    md = f"""# CARE-Lens explainability (SHAP)

Generated by `python src/explain_model.py` (re-run after any model change; reads `artifacts/model.joblib`).

- Model: `{meta['model']}` ({type(pipe.named_steps['model']).__name__}), n = {len(X):,} persons, {len(features)} original features
- Explainer: {ex.method}
- Units: SHAP values are in **{ex.units}** of `CARE_GAP_Y2`; base value = {ex.base_value:+.4f}
  ({'= ' + format(1 / (1 + np.exp(-ex.base_value)), '.1%') + ' risk at the base' if ex.units == 'log-odds' else ''}).
  For a person, base value + sum of the {len(features)} feature SHAP values = the model's {ex.units} output.
- Transformed columns are mapped back to original features: scaled value + missing-indicator for numeric
  features, sum of one-hot columns for categoricals. A driver for a missing value therefore means
  "the fact that this was not reported (plus the imputed median)".
- For a linear model with an independent (interventional) masker, feature SHAP = coef x (x - background mean)
  in standardised space, i.e. the contribution relative to an average person in the 500-row background.
{''.join('- Note: ' + n + chr(10) for n in ex.notes)}- Runtime: SHAP {ex.seconds:.1f}s; whole script {runtime:.1f}s.

## Sanity checks

| check | result |
|---|---|
| Additivity, max abs error (all {len(X):,} rows, {ex.units}) | {add['max_abs_err_all']:.2e} |
| Additivity, mean abs error (all rows) | {add['mean_abs_err_all']:.2e} |
| Additivity, max abs error (random 1,000 rows) | {add['max_abs_err_sample1000']:.2e} |
| Reconstructed probability vs `pipeline.predict_proba`, max abs error | {format(add['max_abs_err_vs_predict_proba'], '.2e') if ex.explains_final_output else 'n/a: SHAP explains the pre-calibration base model; Spearman(base output, final probability) = ' + format(add['spearman_base_output_vs_final_proba'], '.4f')} |
""" + "\n".join(f"| Drivers contract: {k} | {v} |" for k, v in checks.items()) + f"""

## Global top-10 drivers (mean |SHAP|)

`corr_value_shap` = correlation between the raw feature value and its SHAP value (sign = direction of effect;
NaN-safe, computed on non-missing values).

{md_table(top10)}

## Per-patient drivers: demographic exclusion and frequencies

`patient_drivers.parquet` ranks the top 5 drivers per person among NON-demographic features only.
Excluded (`explain.DEMOGRAPHIC_FEATURES`): {', '.join(E.DEMOGRAPHIC_FEATURES)}. Why: they are not actionable
for a clinician, and being relative to the population average they swamp everyone's list (AGE_CHILD="Adult"
was a top-5 driver for 15,017 of 15,382 people); a review note must also never present race, sex or similar as a
reason. They remain in the model, in `shap_values.parquet` and in the global importance table (`demographic`
column); each person's summed demographic SHAP is in the extra column `demographic_shap_total`, so the drivers
plus that total plus the remaining small contributions still add up to the model output.
SES, insurance, education, income and HIBPDXY1 remain eligible.

How often each eligible feature appears in a person's top 5 (n = {len(X):,}):

{md_table(dfreq.round(3), floatfmt=".3f")}

## Signal importance

{md_table(si[['signal_label', 'n_features', 'sum_mean_abs_shap', 'share', 'mean_abs_per_feature', 'pct_top1_driver', 'pct_in_top5_drivers']])}

## Missing-value effects

A missing value contributes through the imputed median and the (standardised) missing indicator. For
features that are almost never missing the standardised indicator is huge (z ~ 1/sqrt(p)), so the few
non-responders get large SHAP values that rest on a handful of people. These are faithful to the model
but NOT clinically meaningful; treat a top driver whose value is "Not reported" for a rarely-missing item
with caution. Flagged (<1% missing and |mean SHAP when missing| > 0.5 log-odds):
{', '.join(f"{r.feature} (n={r.n_missing}, {r.mean_shap_missing:+.2f})" for r in flagged.itertuples()) or 'none'}.
Fix belongs in the pipeline (e.g. no missing indicator / no scaling of indicators for <1% missing items).

{md_table(miss.round(3), floatfmt=".3f")}

## Explainer coverage (tested 2026-10-09 on test fits of each model type, outputs written to a scratch dir)

| model in Pipeline "model" step | explainer used | units | SHAP time (15,382 rows) | max additivity error |
|---|---|---|---|---|
| LogisticRegression | LinearExplainer, 500-row background | log-odds | ~1 s | 2e-15 |
| LGBMClassifier (300 trees) | TreeExplainer, path-dependent | log-odds | 3.8 s | 1e-14 |
| XGBClassifier (300 trees) | TreeExplainer, path-dependent | log-odds | 3.0 s | 6e-6 (float32) |
| CatBoostClassifier (300 it.) | TreeExplainer, path-dependent | log-odds | 1.7 s | 1e-14 |
| RandomForest (500 trees, leaf 10, balanced) | TreeExplainer, path-dependent, 4 processes | probability | 910 s | 3e-13 |
| CalibratedClassifierCV(RF, cv=3, isotonic) | mean of 3 base-RF TreeExplainers | probability (pre-calibration) | 614 s | 5e-14 vs base output |
| VotingClassifier (soft: LR+LGBM+RF) | generic permutation SHAP, 25 bg rows | log-odds | 347 s | 2e-15 |
| StackingClassifier (LGBM+RF -> LR) | generic permutation SHAP, 25 bg rows | log-odds | 343 s | 5e-15 |

Generic fallback validation: on the logistic model it reproduces exact linear SHAP to 9e-16. Its Monte-Carlo
noise matters for ranking: with 25 background rows, two seeds agreed on the rank-1 driver for 67% of persons
(top-5 overlap 76%, SHAP correlation 0.96) on the voting model, so the default is now 100 background rows
(`CARELENS_GENERIC_BG`, ~4x the time). Forests: exact TreeSHAP costs ~0.2 s/row single-core for 500 deep trees;
it is parallelised over `CARELENS_TREE_JOBS` (default 4) processes; `CARELENS_TREE_APPROX=1` switches to the fast
Saabas approximation (additive, not Shapley) if time is critical. RandomForest SHAP is in probability units, so
its magnitudes are not comparable with log-odds models; rankings and directions are.

## Change log

- 2026-10-09: foundation added `AGE_CHILD` and `AGE_65PLUS` and fills children's `HIBPDXY1` with 0.
  Before, HIBPDXY1 was the #1 global driver (mean |SHAP| 0.40) only because it is asked of adults:
  children were missing (SHAP -0.89, a child proxy) while adults with vs without high blood pressure differed
  little (+0.29 vs +0.26). Age group is now explicit, and HIBPDXY1 text no longer implies "adult".

## Spot checks (plain English, exactly as the agent will receive them)

""" + "\n\n".join(spot) + "\n\nFigures: `shap_global_bar.png`, `shap_beeswarm.png`, `shap_signal_importance.png`.\n"
    (res / "explain.md").write_text(md, encoding="utf-8")
    print(f"done in {runtime:.1f}s")


if __name__ == "__main__":
    main()
