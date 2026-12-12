"""Subgroup performance / fairness audit of whatever model currently owns artifacts/.

Re-runnable: reads artifacts/oof_predictions.parquet and artifacts/model_meta.json AT RUN TIME (the modeling agent
overwrites them with the final model), joins to the dataset meta, and reports per subgroup:
n, positives, prevalence, AUROC (+ household-cluster bootstrap 95% CI when >=20 positives and >=20 negatives),
calibration-in-the-large (mean predicted risk vs observed rate, O/E), and at the model_meta threshold:
flag rate, sensitivity/TPR (+ bootstrap CI), FPR, PPV. Equal-opportunity view: TPR gap vs the overall TPR and vs the
best-served group within each attribute; gaps > 0.10 are flagged.

Run:  python src/experiments/fairness.py
Outputs: reports/results/fairness_table.csv, fairness_gaps.csv, fairness_tpr_flag.png, fairness_summary.json

Codes verified in MEPS codebooks h225cb.pdf (Panel 24) and h234cb.pdf (Panel 25):
  RACETHX 1 Hispanic, 2 NH White only, 3 NH Black only, 4 NH Asian only, 5 NH other/multiple
  INSCOVY1 1 any private, 2 public only, 3 uninsured
  POVCATY1 1 poor/negative, 2 near poor, 3 low income, 4 middle income, 5 high income
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402

N_BOOT = 1000
MIN_CLASS_FOR_CI = 20
GAP_FLAG = 0.10

LABELS = {
    "INSCOVY1": {1: "Any private", 2: "Public only", 3: "Uninsured"},
    "RACETHX": {1: "Hispanic", 2: "NH White only", 3: "NH Black only", 4: "NH Asian only", 5: "NH other/multiple"},
    "POVCATY1": {1: "Poor/negative", 2: "Near poor", 3: "Low income", 4: "Middle income", 5: "High income"},
    "SEX": {1: "Male", 2: "Female"},
    "PANEL": {24: "Panel 24 (2019-20)", 25: "Panel 25 (2020-21)"},
}
ATTR_NAMES = {"INSCOVY1": "Insurance", "RACETHX": "Race/ethnicity", "POVCATY1": "Poverty", "SEX": "Sex",
              "AGEGRP": "Age group", "PANEL": "Panel"}
AGE_BINS = [-1, 17, 34, 49, 64, 200]
AGE_LABELS = ["0-17", "18-34", "35-49", "50-64", "65+"]


def load():
    oof = pd.read_parquet(C.ARTIFACTS / "oof_predictions.parquet")
    meta_j = json.loads((C.ARTIFACTS / "model_meta.json").read_text())
    ds = get_dataset(C.MAIN_FEATURES)
    m = ds.meta.drop(columns=["DUID", "PANEL", C.WEIGHT]).assign(_y=ds.y)
    df = oof.merge(m, on=C.ID, how="left", validate="one_to_one")
    assert df.AGEY1X.notna().all(), "OOF rows not found in dataset"
    assert (df.y == df._y).all(), "OOF labels disagree with dataset labels"
    df["AGEGRP"] = pd.cut(df.AGEY1X, AGE_BINS, labels=AGE_LABELS).astype(str)
    return df.drop(columns="_y"), meta_j


def boot_members(groups, seed=C.SEED, n=N_BOOT):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(inv))
    members = [order[a:b] for a, b in zip(starts, ends)]
    return [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]


def group_stats(y, p, flag, boots):
    pos, neg = int(y.sum()), int((1 - y).sum())
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    r = {"n": len(y), "positives": pos, "prevalence": y.mean(), "mean_risk": p.mean(),
         "o_to_e": y.mean() / p.mean(), "flag_rate": flag.mean(),
         "tpr": tp / pos if pos else np.nan, "fpr": fp / neg if neg else np.nan,
         "ppv": tp / flag.sum() if flag.sum() else np.nan, "flagged": int(flag.sum()), "tp": tp}
    r["auroc"] = roc_auc_score(y, p) if 0 < pos < len(y) else np.nan
    r["auroc_lo"] = r["auroc_hi"] = r["tpr_lo"] = r["tpr_hi"] = np.nan
    if pos >= MIN_CLASS_FOR_CI and neg >= MIN_CLASS_FOR_CI:
        a, t = [], []
        for idx in boots:
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            a.append(roc_auc_score(yy, p[idx]))
            t.append((flag[idx] & (yy == 1)).sum() / yy.sum())
        r["auroc_lo"], r["auroc_hi"] = np.quantile(a, [.025, .975])
        r["tpr_lo"], r["tpr_hi"] = np.quantile(t, [.025, .975])
    return r


def figure(tab, path, thr, fr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab[tab.attribute != "Overall"].copy()
    overall = tab[tab.attribute == "Overall"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 8.5), sharey=True)
    yy = np.arange(len(t))
    lab = [f"{a}: {g}  (n={n:,})" for a, g, n in zip(t.attribute, t.group, t.n)]
    # TPR with CI
    ax = axes[0]
    err = np.vstack([(t.tpr - t.tpr_lo).fillna(0).clip(lower=0), (t.tpr_hi - t.tpr).fillna(0).clip(lower=0)])
    ax.errorbar(t.tpr, yy, xerr=err, fmt="o", ms=6, color="#2a78d6", ecolor="#9fb9de", elinewidth=2, capsize=0)
    ax.axvline(overall.tpr, color="#52514e", ls="--", lw=1)
    ax.axvspan(overall.tpr - GAP_FLAG, overall.tpr + GAP_FLAG, color="#e5e4df", alpha=.5, lw=0)
    ax.set_xlabel("Sensitivity (TPR) at model threshold; band = overall +-0.10")
    ax.set_title("Equal opportunity: share of true care-gap cases flagged", fontsize=10.5, loc="left")
    # flag rate vs prevalence
    ax = axes[1]
    ax.scatter(t.flag_rate, yy, s=40, color="#eb6834", label="Flag rate", zorder=3)
    ax.scatter(t.prevalence, yy, s=40, marker="D", facecolor="white", edgecolor="#1baf7a", lw=1.6,
               label="Observed year-2 prevalence", zorder=3)
    ax.axvline(overall.flag_rate, color="#52514e", ls="--", lw=1)
    ax.set_xlabel("Proportion of subgroup")
    ax.set_title("Who gets flagged vs who has the outcome", fontsize=10.5, loc="left")
    ax.legend(frameon=False, loc="lower right")
    for ax in axes:
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e5e4df", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(yy, lab, fontsize=8.5)
    axes[0].invert_yaxis()
    fig.suptitle(f"CARE-Lens subgroup audit (out-of-fold predictions; threshold {thr:.3f} = top {fr:.0%} flagged "
                 f"overall)", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _f(x, d=3):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def _ci(a, lo, hi):
    return _f(a) + ("" if pd.isna(lo) else f" ({lo:.3f}-{hi:.3f})")


def write_md(tab, gaps, summ):
    """Regenerates reports/results/fairness.md from the numbers of THIS run (so it stays in sync on re-runs)."""
    ov = tab.iloc[0]
    L = [f"# CARE-Lens fairness audit",
         "",
         f"*Auto-generated by `src/experiments/fairness.py` from `artifacts/oof_predictions.parquet` "
         f"(model `{summ['model']}`, trained {summ['model_trained_at']}). Re-run the script after the final model is "
         f"written; every number below will be regenerated.*",
         "",
         "## Setup",
         "",
         f"- Predictions are **out-of-fold** (household-grouped 5-fold CV), so every person is scored by a model that "
         f"never saw their household. n = {summ['n']:,}.",
         f"- Operating point: the threshold in `model_meta.json` = **{summ['threshold']:.4f}** (chosen so about "
         f"{summ['nominal_flag_rate']:.0%} of everyone is flagged for outreach). The SAME threshold is applied to every "
         "group, as it would be in deployment.",
         "- Fairness lens: **equal opportunity** - among people who really do experience a care gap in year 2, is the "
         "share the tool flags (sensitivity / TPR) similar across groups? A gap of more than 0.10 from the overall "
         "TPR is flagged.",
         "- Also reported: AUROC (ranking quality inside the group, threshold-free), calibration-in-the-large "
         "(observed rate / mean predicted risk, O/E; 1.00 = perfect), flag rate, false-positive rate and PPV.",
         f"- 95% CIs: household-cluster bootstrap ({summ['n_boot']} resamples within the subgroup), shown only when "
         f"the group has at least {MIN_CLASS_FOR_CI} positives and {MIN_CLASS_FOR_CI} negatives. Estimates are "
         "unweighted (sample, not survey-weighted population) figures.",
         "- Subgroup codes were verified in the MEPS codebooks (h225cb.pdf Panel 24, h234cb.pdf Panel 25): RACETHX "
         "1 Hispanic, 2 NH White only, 3 NH Black only, 4 NH Asian only, 5 NH other/multiple; INSCOVY1 1 any "
         "private, 2 public only, 3 uninsured; POVCATY1 1 poor/negative ... 5 high income. All variables are "
         "year-1 values.",
         "",
         f"Overall: prevalence {_f(ov.prevalence)}, AUROC {_ci(ov.auroc, ov.auroc_lo, ov.auroc_hi)}, flag rate "
         f"{_f(ov.flag_rate)}, TPR {_ci(ov.tpr, ov.tpr_lo, ov.tpr_hi)}, PPV {_f(ov.ppv)}, O/E {_f(ov.o_to_e, 2)}.",
         "",
         "## Subgroup table",
         "",
         "| Attribute | Group | n | Cases | Prevalence | AUROC (95% CI) | O/E | Flag rate | TPR (95% CI) | FPR | PPV "
         "| TPR - overall |",
         "|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|"]
    for _, r in tab.iterrows():
        flag = " **(>0.10)**" if r.flag_tpr_gap else ""
        L.append(f"| {r.attribute} | {r.group} | {r.n:,} | {r.positives:,} | {_f(r.prevalence)} | "
                 f"{_ci(r.auroc, r.auroc_lo, r.auroc_hi)} | {_f(r.o_to_e, 2)} | {_f(r.flag_rate)} | "
                 f"{_ci(r.tpr, r.tpr_lo, r.tpr_hi)} | {_f(r.fpr)} | {_f(r.ppv)} | {r.tpr_gap_vs_overall:+.3f}{flag} |")
    L += ["", "## Largest within-attribute gaps", "",
          "| Attribute | Highest TPR | Lowest TPR | TPR range | >0.10? | AUROC range | Flag-rate range | O/E range |",
          "|---|---|---|---:|---|---:|---:|---|"]
    for _, r in gaps.iterrows():
        L.append(f"| {r.attribute} | {r.max_tpr_group} ({_f(r.max_tpr)}) | {r.min_tpr_group} ({_f(r.min_tpr)}) | "
                 f"{_f(r.tpr_range)} | {'yes' if r['flag_gt_0.10'] else 'no'} | {_f(r.auroc_range)} | "
                 f"{_f(r.flag_rate_range)} | {_f(r.o_to_e_min, 2)}-{_f(r.o_to_e_max, 2)} |")

    sub = tab[tab.attribute != "Overall"]
    flagged = sub[sub.flag_tpr_gap]
    low = flagged[flagged.tpr_gap_vs_overall < 0]
    high = flagged[flagged.tpr_gap_vs_overall > 0]
    corr = np.corrcoef(sub.prevalence, sub.tpr)[0, 1]
    oe_lo, oe_hi = sub.o_to_e.min(), sub.o_to_e.max()
    big = sub[sub.n >= 1000]
    worst_auc = sub.loc[sub.auroc.idxmin()]
    L += ["", "## What this means", "",
          f"1. **Equal opportunity is not met at a single threshold.** {len(flagged)} of {len(sub)} subgroups have a "
          f"TPR more than 0.10 away from the overall {_f(ov.tpr)}. Under-served (lower TPR): "
          + (", ".join(f"{r.attribute.lower()} {r.group} ({_f(r.tpr)})" for _, r in low.iterrows()) or "none")
          + ". Higher-than-average TPR: "
          + (", ".join(f"{r.attribute.lower()} {r.group} ({_f(r.tpr)})" for _, r in high.iterrows()) or "none")
          + ".",
          f"2. **The gaps mostly track base rates, not broken ranking.** Across subgroups, TPR and prevalence "
          f"correlate at r = {corr:.2f}. With one global threshold, a group whose members genuinely have more "
          "risk factors (uninsured, poor) gets more of its cases above the line, and a low-prevalence group "
          "gets fewer. Within-group calibration is close to fair: "
          f"O/E ranges {oe_lo:.2f}-{oe_hi:.2f}, i.e. predicted risk is neither systematically inflated nor deflated "
          "for any group. Among subgroups with n >= 1,000 other than the one below, AUROC ranges "
          f"{big.drop(worst_auc.name, errors='ignore').auroc.min():.3f}-"
          f"{big.drop(worst_auc.name, errors='ignore').auroc.max():.3f}.",
          f"3. **Exception - discrimination is genuinely weaker for {worst_auc.attribute.lower()} {worst_auc.group}** "
          f"(AUROC {_ci(worst_auc.auroc, worst_auc.auroc_lo, worst_auc.auroc_hi)}, n = {worst_auc.n:,}, "
          f"{worst_auc.positives} cases). "
          + ("For children this is expected from the data: the adult self-administered items (ADGENH2, K6SUM2, "
             "PHQ22) are missing by design for under-18s, care gaps are reported by a household proxy, and only "
             f"{worst_auc.positives} children are positive. The tool should not be used to screen children without "
             "a child-specific model or explicit acknowledgement of this." if worst_auc.group == "0-17" else
             "Treat this group's results with caution."),
          "4. **Small groups have wide uncertainty.** Groups with fewer than 100 cases ("
          + ", ".join(f"{r.group}: {r.positives} cases, TPR CI {_f(r.tpr_lo)}-{_f(r.tpr_hi)}"
                      for _, r in sub[sub.positives < 100].iterrows())
          + ") have wide CIs; differences there may be noise and need more data before claiming bias or its absence.",
          "5. **Policy choice, not a bug.** If the deployment goal is equal opportunity, options are (a) "
          "group-aware thresholds (raises legal/ethical questions about using protected attributes at decision "
          "time), (b) a capacity rule per clinic/payer segment, or (c) accept unequal TPR because it reflects "
          "unequal need, and report it. Attributes with no within-attribute TPR range above 0.10: "
          + (", ".join(gaps.loc[~gaps["flag_gt_0.10"], "attribute"]) or "none") + ". The current numbers describe the "
          "model in `artifacts/` at run time; re-run after the final model is chosen.",
          "",
          "Figure: `fairness_tpr_flag.png` (left: TPR with 95% CI and the overall +-0.10 band; right: flag rate vs "
          "observed prevalence). Tables: `fairness_table.csv`, `fairness_gaps.csv`."]
    (C.RESULTS / "fairness.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    t0 = time.time()
    df, mj = load()
    thr = float(mj["threshold"])
    y, p, g = df.y.to_numpy(int), df.risk.to_numpy(float), df.DUID.to_numpy()
    flag = p >= thr
    rows = []
    boots_all = boot_members(g)
    rows.append({"attribute": "Overall", "group": "All", **group_stats(y, p, flag, boots_all)})
    for attr in ["INSCOVY1", "RACETHX", "POVCATY1", "SEX", "AGEGRP", "PANEL"]:
        for val in sorted(df[attr].dropna().unique(), key=lambda v: (str(type(v)), v)):
            m = (df[attr] == val).to_numpy()
            boots = boot_members(g[m], seed=C.SEED + 1)
            name = LABELS.get(attr, {}).get(val, str(val))
            rows.append({"attribute": ATTR_NAMES[attr], "group": name, "code": val,
                         **group_stats(y[m], p[m], flag[m], boots)})
    tab = pd.DataFrame(rows)
    ov = tab.iloc[0]
    tab["tpr_gap_vs_overall"] = tab.tpr - ov.tpr
    tab["flag_tpr_gap"] = tab.tpr_gap_vs_overall.abs() > GAP_FLAG
    tab.to_csv(C.RESULTS / "fairness_table.csv", index=False)

    gaps = []
    for attr, t in tab[tab.attribute != "Overall"].groupby("attribute", sort=False):
        best, worst = t.loc[t.tpr.idxmax()], t.loc[t.tpr.idxmin()]
        gaps.append({"attribute": attr, "max_tpr_group": best.group, "max_tpr": best.tpr,
                     "min_tpr_group": worst.group, "min_tpr": worst.tpr, "tpr_range": best.tpr - worst.tpr,
                     "flag_gt_0.10": best.tpr - worst.tpr > GAP_FLAG,
                     "auroc_range": t.auroc.max() - t.auroc.min(),
                     "flag_rate_range": t.flag_rate.max() - t.flag_rate.min(),
                     "o_to_e_min": t.o_to_e.min(), "o_to_e_max": t.o_to_e.max()})
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(C.RESULTS / "fairness_gaps.csv", index=False)
    figure(tab, C.RESULTS / "fairness_tpr_flag.png", thr, float(mj.get("flag_rate", flag.mean())))
    summ = {"model": mj.get("model"), "model_trained_at": mj.get("trained_at"), "threshold": thr,
            "nominal_flag_rate": mj.get("flag_rate"), "n": int(len(y)), "n_boot": N_BOOT,
            "runtime_sec": round(time.time() - t0, 1),
            "note": "Unweighted (sample) estimates; bootstrap resamples households (DUID) within subgroup."}
    (C.RESULTS / "fairness_summary.json").write_text(json.dumps(summ, indent=2))
    write_md(tab, gaps, summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = ["attribute", "group", "n", "positives", "prevalence", "auroc", "auroc_lo", "auroc_hi", "mean_risk",
            "o_to_e", "flag_rate", "tpr", "tpr_lo", "tpr_hi", "fpr", "ppv", "tpr_gap_vs_overall", "flag_tpr_gap"]
    print(json.dumps(summ))
    print(tab[cols].round(3).to_string())
    print(gaps.round(3).to_string())


if __name__ == "__main__":
    main()
