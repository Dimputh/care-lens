"""Signal ablation (pooled Panels 24+25) and the Panel-24 communication sub-model.

Run:  python -m src.experiments.ablation      (from the project root)
   or python src/experiments/ablation.py

Outputs (reports/results/):
  ablation_table.csv            per configuration x model: AUROC/AUPRC mean+-sd over folds, pooled OOF AUROC,
                                dAUROC vs 'all' with paired household-cluster bootstrap 95% CI
  ablation_new_cases.csv        AUROC among people with NO year-1 care/Rx gap (the "new cases" subgroup)
  communication_table.csv       Panel-24 MAIN vs MAIN+communication vs communication alone (+ responders only)
  ablation_auroc.png            bar chart with CIs
  ablation_summary.json         run metadata

Design notes
  * Every configuration within an analysis uses the SAME folds (fold_ids, seed 42, household-grouped) because
    y and groups are identical across configurations; this is asserted.
  * The bootstrap draws one set of household resamples and reuses it for every configuration and both models,
    so dAUROC CIs are paired (same people in both arms of every comparison).
  * Communication items exist only in Panel 24, so the pooled ablation has three behavioural signals
    (medication, appointments, patient_reported) + context; communication is assessed in Part B.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # .../src
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset, load_analytic  # noqa: E402
from carelens.evaluate import fold_ids, grouped_cv, summarize  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402

N_BOOT = 1000
MODELS = {
    "lr": dict(C=0.01),  # same as the deployed model (artifacts/model_meta.json)
    "lgbm": dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
}
# OOF cache (checkpoint) so an interrupted run resumes without refitting; delete to force a refit
CACHE_PATH = C.RESULTS / "ablation_oof_cache.pkl"
CACHE = pd.read_pickle(CACHE_PATH) if CACHE_PATH.exists() else {}
PRIOR_GAP = ["DLAYCA2", "AFRDCA2", "DLAYPM2", "AFRDPM2", "DLAYDN2", "AFRDDN2"]
# Year-1 analogue of the label (label = delayed/unaffordable medical care or Rx in year 2; dental not in label)
Y1_GAP_ITEMS = ["DLAYCA2", "AFRDCA2", "DLAYPM2", "AFRDPM2"]


def sig(name):
    return [f for f in C.SIGNALS[name] if f not in C.DROPPED]


CONTEXT = [f for f in C.MAIN_FEATURES if C.signal_of(f) == "context"]
BEHAV = ["medication", "appointments", "patient_reported"]


def pooled_configs():
    allf = list(C.MAIN_FEATURES)
    cfg = {}
    for s in BEHAV:
        cfg[f"{s} only"] = sig(s)
    for s in BEHAV:
        cfg[f"{s} + context"] = sig(s) + CONTEXT
    cfg["context only"] = CONTEXT
    cfg["all signals, no context"] = [f for f in allf if f not in CONTEXT]
    cfg["all (MAIN_FEATURES)"] = allf
    for s in BEHAV:
        cfg[f"all minus {s}"] = [f for f in allf if f not in sig(s)]
    cfg["all minus prior-gap items"] = [f for f in allf if f not in PRIOR_GAP]
    cfg["prior-gap items only"] = PRIOR_GAP
    cfg["prior-gap items + context"] = PRIOR_GAP + CONTEXT
    return cfg


def household_boot_indices(groups, n=N_BOOT, seed=C.SEED):
    """List of index arrays, each a household-cluster resample. Shared across all comparisons (paired)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(inv))
    members = [order[a:b] for a, b in zip(starts, ends)]
    return [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]


def auc_cols(y, P):
    """AUROC of every column of P (n x K) against y, via average ranks (Mann-Whitney), vectorised."""
    r = rankdata(P, axis=0)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


class BootAUC:
    """AUROC of every OOF vector on every shared household resample (optionally within a row mask).
    Paired: all configurations/models are scored on the same resampled people."""

    def __init__(self, y, oof, boots, mask=None):
        self.keys = list(oof)
        P = np.column_stack([oof[k] for k in self.keys])
        mask = np.ones(len(y), bool) if mask is None else mask
        self.point = dict(zip(self.keys, auc_cols(y[mask], P[mask])))
        A = []
        for idx in boots:
            idx = idx[mask[idx]]
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            A.append(auc_cols(yy, P[idx]))
        self.A = np.asarray(A)
        self.col = {k: i for i, k in enumerate(self.keys)}

    def ci(self, k):
        v = self.A[:, self.col[k]]
        return self.point[k], float(np.quantile(v, .025)), float(np.quantile(v, .975))

    def delta(self, ref, alt):
        d = self.A[:, self.col[alt]] - self.A[:, self.col[ref]]
        return (self.point[alt] - self.point[ref], float(np.quantile(d, .025)), float(np.quantile(d, .975)),
                float((d >= 0).mean()))


def run_configs(cfgs, panel=None, subset_mask=None, tag="pooled"):
    """Grouped CV for every config x model on the same rows/folds. Returns oof dict, per-config summary, ds."""
    full = get_dataset(C.P24_FEATURES if panel == 24 else C.MAIN_FEATURES, panel=panel)
    if subset_mask is not None:
        keep = subset_mask(full)
        X0, y, g = full.X[keep].reset_index(drop=True), full.y[keep], full.groups[keep]
        meta = full.meta[keep].reset_index(drop=True)
    else:
        X0, y, g, meta = full.X, full.y, full.groups, full.meta
    ref_folds = fold_ids(y, g)
    oof, rows = {}, []
    for model, params in MODELS.items():
        for name, feats in cfgs.items():
            t = time.time()
            key = f"{tag}|{model}|{name}|{','.join(feats)}|{len(y)}|{params}"
            if key in CACHE:
                p, pf = CACHE[key]
            else:
                pipe = make_pipeline(model, feats, **dict(params))
                p, folds, pf = grouped_cv(pipe, X0[feats], y, g)
                assert (folds == ref_folds).all(), "folds differ across configurations"
                CACHE[key] = (p, pf)
                pd.to_pickle(CACHE, CACHE_PATH)
            oof[(model, name)] = p
            s = summarize(pf)
            rows.append({"model": model, "config": name, "n_features": len(feats),
                         "auroc_mean": s["auroc"], "auroc_sd": s["auroc_sd"],
                         "auprc_mean": s["auprc"], "auprc_sd": s["auprc_sd"],
                         "auroc_pooled_oof": roc_auc_score(y, p), "auprc_pooled_oof": average_precision_score(y, p)})
            print(f"  [{model:4s}] {name:32s} AUROC {s['auroc']:.4f}+-{s['auroc_sd']:.4f}  ({time.time()-t:.1f}s)",
                  flush=True)
    return oof, pd.DataFrame(rows), y, g, X0, meta


def add_deltas(table, ba, ref_name):
    out = []
    for _, r in table.iterrows():
        d = (0.0, np.nan, np.nan, np.nan) if r.config == ref_name else ba.delta((r.model, ref_name), (r.model, r.config))
        out.append({"delta_auroc_vs_ref": d[0], "delta_ci_lo": d[1], "delta_ci_hi": d[2], "p_boot_delta_ge0": d[3]})
    return pd.concat([table.reset_index(drop=True), pd.DataFrame(out)], axis=1)


EXTRA_PAIRS = [("patient_reported + context", "all (MAIN_FEATURES)"),
               ("prior-gap items + context", "all (MAIN_FEATURES)"),
               ("context only", "all minus prior-gap items"),
               ("context only", "all (MAIN_FEATURES)"),
               ("all minus prior-gap items", "all (MAIN_FEATURES)")]


def extra_deltas(y, oof, boots, new, ba_all=None, ba_new=None):
    """Targeted paired comparisons (alt - ref) for the write-up, everyone and the no-year-1-gap subgroup."""
    ba_all = ba_all or BootAUC(y, oof, boots)
    ba_new = ba_new or BootAUC(y, oof, boots, new)
    rows = []
    for lab, b in [("everyone", ba_all), ("no year-1 care/Rx gap", ba_new)]:
        for m in MODELS:
            for ref, alt in EXTRA_PAIRS:
                d = b.delta((m, ref), (m, alt))
                rows.append({"subgroup": lab, "model": m, "ref": ref, "alt": alt, "delta_auroc": d[0],
                             "ci_lo": d[1], "ci_hi": d[2], "p_boot_delta_ge0": d[3]})
    pd.DataFrame(rows).to_csv(C.RESULTS / "ablation_extra_deltas.csv", index=False)


def figure(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [c for c in pooled_configs()]
    colors = {"lr": "#2a78d6", "lgbm": "#eb6834"}
    labels = {"lr": "Logistic regression (C=0.01)", "lgbm": "LightGBM"}
    fig, ax = plt.subplots(figsize=(9, 7.5))
    yy = np.arange(len(order))
    h = 0.38
    for j, m in enumerate(["lr", "lgbm"]):
        t = tab[tab.model == m].set_index("config").loc[order]
        ref = t.loc["all (MAIN_FEATURES)", "auroc_pooled_oof"]
        # CI for each bar = AUROC(all) + delta CI, i.e. CI of the config's AUROC conditional on paired draws
        lo = (t.auroc_pooled_oof - (ref + t.delta_ci_lo.fillna(0))).clip(lower=0)
        hi = ((ref + t.delta_ci_hi.fillna(0)) - t.auroc_pooled_oof).clip(lower=0)
        ax.barh(yy + (j - .5) * h, t.auroc_pooled_oof - 0.5, left=0.5, height=h - 0.04, color=colors[m],
                label=labels[m], xerr=[lo, hi], error_kw=dict(ecolor="#52514e", lw=1, capsize=2))
    ref_lr = tab[(tab.model == "lr") & (tab.config == "all (MAIN_FEATURES)")].auroc_pooled_oof.iloc[0]
    ax.axvline(ref_lr, color="#52514e", lw=1, ls="--")
    ax.set_yticks(yy, order)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 0.86)
    ax.set_xlabel("Pooled out-of-fold AUROC, household-grouped 5-fold CV (bars start at 0.5 = chance)")
    ax.set_title("CARE-Lens signal ablation, Panels 24+25 (n=15,382)\n"
                 "Error bars: paired household-bootstrap 95% CI of the gap to 'all'", fontsize=11, loc="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e4df", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    R = C.RESULTS
    # ---------------- Part A: pooled ablation ----------------
    print("Part A: pooled ablation")
    cfgs = pooled_configs()
    oof, tab, y, g, X, meta = run_configs(cfgs)
    boots = household_boot_indices(g)
    print("  bootstrap (pooled)...", flush=True)
    ba = BootAUC(y, oof, boots)
    tab = add_deltas(tab, ba, "all (MAIN_FEATURES)")
    tab["auroc_ci_lo"] = [ba.ci((m, c))[1] for m, c in zip(tab.model, tab.config)]
    tab["auroc_ci_hi"] = [ba.ci((m, c))[2] for m, c in zip(tab.model, tab.config)]
    tab.to_csv(R / "ablation_table.csv", index=False)

    # New cases: no year-1 delayed/unaffordable medical care or Rx (NaN counted as 'no')
    y1gap = (X[Y1_GAP_ITEMS].fillna(0) == 1).any(axis=1).to_numpy()
    y1gap_any6 = (X[PRIOR_GAP].fillna(0) == 1).any(axis=1).to_numpy()
    new = ~y1gap
    nc_rows = []
    masks = [("everyone", np.ones(len(y), bool)), ("no year-1 care/Rx gap", new),
             ("had year-1 care/Rx gap", y1gap), ("no year-1 gap of any kind incl. dental", ~y1gap_any6)]
    bam = {lab: (ba if lab == "everyone" else BootAUC(y, oof, boots, mask)) for lab, mask in masks}
    for m in MODELS:
        for name in ["all (MAIN_FEATURES)", "all minus prior-gap items", "context only", "prior-gap items + context"]:
            for lab, mask in masks:
                a, lo, hi = bam[lab].ci((m, name))
                nc_rows.append({"model": m, "config": name, "subgroup": lab, "n": int(mask.sum()),
                                "positives": int(y[mask].sum()), "prevalence": float(y[mask].mean()),
                                "auroc": a, "ci_lo": lo, "ci_hi": hi,
                                "auprc": average_precision_score(y[mask], oof[(m, name)][mask])})
    nc = pd.DataFrame(nc_rows)
    nc.to_csv(R / "ablation_new_cases.csv", index=False)
    # Paired: in new cases, does dropping prior-gap items matter?
    nc_delta = {m: bam["no year-1 care/Rx gap"].delta((m, "all (MAIN_FEATURES)"), (m, "all minus prior-gap items"))
                for m in MODELS}
    case_stats = {"share_of_y2_cases_without_y1_care_rx_gap": float(new[y == 1].mean()),
                  "share_of_y2_cases_without_any_y1_gap_incl_dental": float((~y1gap_any6)[y == 1].mean()),
                  "y2_rate_given_y1_gap": float(y[y1gap].mean()), "y2_rate_given_no_y1_gap": float(y[new].mean())}
    extra_deltas(y, oof, boots, new, ba, bam["no year-1 care/Rx gap"])
    figure(tab, R / "ablation_auroc.png")

    # ---------------- Part B: communication (Panel 24) ----------------
    print("Part B: Panel-24 communication sub-model")
    COMM = list(C.COMMUNICATION)
    bcfg = {"MAIN_FEATURES": list(C.MAIN_FEATURES), "MAIN + communication (P24_FEATURES)": list(C.P24_FEATURES),
            "communication only": COMM, "communication + context": COMM + CONTEXT}
    oof24, tab24, y24, g24, X24, _ = run_configs(bcfg, panel=24, tag="p24")
    boots24 = household_boot_indices(g24)
    ba24 = BootAUC(y24, oof24, boots24)
    tab24 = add_deltas(tab24, ba24, "MAIN_FEATURES")
    tab24["auroc_ci_lo"] = [ba24.ci((m, c))[1] for m, c in zip(tab24.model, tab24.config)]
    tab24["auroc_ci_hi"] = [ba24.ci((m, c))[2] for m, c in zip(tab24.model, tab24.config)]
    tab24.insert(0, "population", "Panel 24, everyone")
    resp = X24[COMM].notna().any(axis=1).to_numpy()
    # (i) same OOF predictions, evaluated among communication responders
    rr = []
    ba24r = BootAUC(y24, oof24, boots24, resp)
    for m in MODELS:
        for name in bcfg:
            a, lo, hi = ba24r.ci((m, name))
            d = (ba24r.delta((m, "MAIN_FEATURES"), (m, name))
                 if name != "MAIN_FEATURES" else (0.0, np.nan, np.nan, np.nan))
            rr.append({"population": "Panel 24, responders (eval only; models fit on all P24)", "model": m,
                       "config": name, "auroc_pooled_oof": a, "auroc_ci_lo": lo, "auroc_ci_hi": hi,
                       "delta_auroc_vs_ref": d[0], "delta_ci_lo": d[1], "delta_ci_hi": d[2],
                       "p_boot_delta_ge0": d[3]})
    # (ii) refit within responders only (own folds)
    print("Part B (ii): refit within communication responders")
    oofr, tabr, yr, gr, Xr, _ = run_configs(bcfg, panel=24,
                                            subset_mask=lambda ds: ds.X[COMM].notna().any(axis=1).to_numpy(), tag="p24resp")
    bootsr = household_boot_indices(gr)
    bar = BootAUC(yr, oofr, bootsr)
    tabr = add_deltas(tabr, bar, "MAIN_FEATURES")
    tabr["auroc_ci_lo"] = [bar.ci((m, c))[1] for m, c in zip(tabr.model, tabr.config)]
    tabr["auroc_ci_hi"] = [bar.ci((m, c))[2] for m, c in zip(tabr.model, tabr.config)]
    tabr.insert(0, "population", "Panel 24 responders, refit")
    comm = pd.concat([tab24, pd.DataFrame(rr), tabr], ignore_index=True)
    comm.to_csv(R / "communication_table.csv", index=False)

    summary = {
        "runtime_sec": round(time.time() - t0, 1), "n_boot": N_BOOT, "models": MODELS,
        "pooled_n": int(len(y)), "pooled_households": int(len(np.unique(g))), "pooled_positives": int(y.sum()),
        "p24_n": int(len(y24)), "p24_responders_n": int(resp.sum()), "p24_responders_pos": int(y24[resp].sum()),
        "p24_responders_households": int(len(np.unique(gr))),
        "case_stats": case_stats,
        "new_cases_delta_all_minus_priorgap": {m: dict(zip(["delta", "lo", "hi", "p_ge0"], v))
                                               for m, v in nc_delta.items()},
        "configs": {k: v for k, v in cfgs.items()},
        "cv_scheme": "StratifiedGroupKFold(5, groups=DUID, shuffle, seed=42); same folds for all configs",
    }
    (R / "ablation_summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(tab.round(4).to_string())
    print(nc.round(4).to_string())
    print(comm.round(4).to_string())
    print(json.dumps(summary["case_stats"], indent=1), json.dumps(summary["new_cases_delta_all_minus_priorgap"]))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
