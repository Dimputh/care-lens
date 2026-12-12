"""Freeze every headline number for the final report and slides into one table.

    python src/freeze_results.py

Reads ONLY files written by the pipeline (artifacts/, reports/results/, data/processed/, reports/progress/eda/);
no number is typed in here. Each row records the source file and the key / row filter it came from.
Writes reports/results/final_results.json and reports/results/final_results.md.
Missing sources are listed as "MISSING" instead of failing, so the freeze shows what has not been generated.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
ART, RES = ROOT / "artifacts", ROOT / "reports" / "results"

ROWS: list[dict] = []
MISSING: list[str] = []


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def add(section, metric, value, source, key):
    if hasattr(value, "item"):
        value = value.item()
    ROWS.append({"section": section, "metric": metric, "value": value, "source": source, "key": key})


def jget(path: Path, key: str):
    """key = dotted path; list indices allowed (cv.auroc_95ci_cluster_bootstrap.0)."""
    d = json.loads(path.read_text())
    for k in key.split("."):
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d


def J(section, metric, path: Path, key: str):
    try:
        add(section, metric, jget(path, key), rel(path), key)
    except FileNotFoundError:
        MISSING.append(rel(path))
    except (KeyError, IndexError) as e:
        MISSING.append(f"{rel(path)}:{key} ({e})")


def csv_row(path: Path, query: str) -> pd.Series | None:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        MISSING.append(rel(path))
        return None
    hit = df.query(query)
    if len(hit) != 1:
        MISSING.append(f"{rel(path)}: '{query}' matched {len(hit)} rows")
        return None
    return hit.iloc[0]


def CSV(section, path: Path, query: str, cols: dict):
    """cols: {column: metric label}."""
    r = csv_row(path, query)
    if r is None:
        return
    for col, label in cols.items():
        add(section, label, r[col], rel(path), f"{query} -> {col}")


def main():
    clog = ROOT / "data" / "processed" / "cleaning_log.json"
    eda = ROOT / "reports" / "progress" / "eda" / "eda_facts.json"
    gm, nm = ART / "model_meta.json", ART / "need_meta.json"

    # Dataset
    s = "Dataset"
    for k, lab in [("final_persons", "Persons"), ("households", "Households"),
                   ("positives", "Care-gap cases (CARE_GAP_Y2=1)"), ("prevalence", "Care-gap prevalence"),
                   ("weighted_prevalence", "Care-gap prevalence, survey-weighted"),
                   ("uses_care_y2", "Used care in year 2 (USES_CARE_Y2=1)"), ("uses_care_rate", "Needs-care rate"),
                   ("uses_care_weighted_rate", "Needs-care rate, survey-weighted"),
                   ("n_features", "Columns in analytic dictionary")]:
        J(s, lab, clog, k)
    for p in ("24", "25"):
        J(s, f"Panel {p} persons", eda, f"by_panel.{p}.n")
        J(s, f"Panel {p} care-gap prevalence (%)", eda, f"by_panel.{p}.prev_pct")
    J(s, "Adults (18+) share (%)", eda, "adults_pct")
    J(s, "Year-2 gap rate if year-1 gap (%)", eda, "persistence.prev_if_gap_y1")
    J(s, "Year-2 gap rate if no year-1 gap (%)", eda, "persistence.prev_if_no_gap_y1")
    J(s, "Share of year-2 gap cases that are new (%)", eda, "persistence.share_of_y2_cases_new")

    # Primary model: needs care
    s = "Primary model: needs care in year 2"
    for lab, k in [("Model", "model"), ("LR C", "params.C"), ("Features", "features"), ("n", "n"),
                   ("Positives", "positives"), ("CV AUROC (mean of 5 folds)", "cv.auroc"),
                   ("CV AUROC SD", "cv.auroc_sd"),
                   ("AUROC 95% CI low (household bootstrap)", "cv.auroc_95ci_cluster_bootstrap.0"),
                   ("AUROC 95% CI high (household bootstrap)", "cv.auroc_95ci_cluster_bootstrap.1"),
                   ("Pooled OOF AUROC", "cv.pooled_oof.auroc"), ("CV AUPRC", "cv.auprc"), ("CV Brier", "cv.brier"),
                   ("Survey-weighted AUROC", "cv.auroc_weighted"),
                   ("Cross-panel AUROC P24->P25", "cross_panel_auroc.P24->P25"),
                   ("Cross-panel AUROC P25->P24", "cross_panel_auroc.P25->P24"),
                   ("Decision threshold (Youden J)", "decision_threshold"),
                   ("At Youden: sensitivity", "at_threshold.sensitivity"),
                   ("At Youden: specificity", "at_threshold.specificity"),
                   ("At Youden: PPV", "at_threshold.ppv"), ("At Youden: NPV", "at_threshold.npv"),
                   ("At Youden: predicted yes (%)", "at_threshold.predicted_yes_pct"),
                   ("Best other config vs chosen LR", "best_vs_lr_auroc_diff")]:
        if k == "features":
            try:
                add(s, lab, len(jget(nm, k)), rel(nm), "len(features)")
            except FileNotFoundError:
                MISSING.append(rel(nm))
            continue
        J(s, lab, nm, k)
    cmp_path = RES / "need_model_compare.csv"
    if cmp_path.exists():
        c = pd.read_csv(cmp_path)
        for r in c.itertuples():
            add(s, f"Candidate AUROC: {r.config}", r.auroc, rel(cmp_path), f"config=={r.config!r} -> auroc")

    # Secondary model: care gap
    s = "Secondary model: care-gap risk"
    for lab, k in [("Model", "model"), ("LR C", "params.C"), ("n", "n"), ("Positives", "positives"),
                   ("CV AUROC (mean of 5 folds)", "cv.auroc"), ("CV AUROC SD", "cv.auroc_sd"),
                   ("AUROC 95% CI low (household bootstrap)", "cv.auroc_95ci_cluster_bootstrap.0"),
                   ("AUROC 95% CI high (household bootstrap)", "cv.auroc_95ci_cluster_bootstrap.1"),
                   ("Pooled OOF AUROC", "cv.pooled_oof.auroc"), ("CV AUPRC", "cv.auprc"), ("CV Brier", "cv.brier"),
                   ("Survey-weighted AUROC", "cv.auroc_weighted"),
                   ("Review threshold (top 15%)", "threshold"), ("Flag rate", "flag_rate")]:
        J(s, lab, gm, k)
    cp = RES / "model_cross_panel.csv"
    for tr, te in [(24, 25), (25, 24)]:
        CSV(s, cp, f"model=='lr' and train_panel=={tr} and test_panel=={te}",
            {"auroc": f"Cross-panel AUROC P{tr}->P{te} (LR)", "auroc_ci_lo": f"Cross-panel P{tr}->P{te} CI low",
             "auroc_ci_hi": f"Cross-panel P{tr}->P{te} CI high"})

    s = "Care-gap operating points (top X% reviewed)"
    th = RES / "model_thresholds.csv"
    for fr in (0.05, 0.10, 0.15, 0.20, 0.30):
        CSV(s, th, f"model=='lr' and abs(flag_rate-{fr})<1e-9",
            {"flagged": f"Top {fr:.0%}: flagged", "sensitivity": f"Top {fr:.0%}: sensitivity",
             "ppv": f"Top {fr:.0%}: PPV", "lift": f"Top {fr:.0%}: lift",
             "reviews_per_case_found": f"Top {fr:.0%}: reviews per case found"})

    # Model comparison (care gap, nested CV)
    s = "Model comparison (care gap, nested grouped CV)"
    md = RES / "model_decision.json"
    for lab, k in [("Best model by AUROC", "best_model"), ("Chosen model", "chosen"),
                   ("Best minus LR AUROC (pooled OOF)", "paired.pooled_oof_auroc_diff"),
                   ("Best minus LR: bootstrap CI low", "paired.boot_ci_lo"),
                   ("Best minus LR: bootstrap CI high", "paired.boot_ci_hi"),
                   ("Tie margin", "tie_margin")]:
        J(s, lab, md, k)
    mc = RES / "model_comparison.csv"
    if mc.exists():
        for r in pd.read_csv(mc).itertuples():
            add(s, f"Nested CV AUROC: {r.label}", r.auroc, rel(mc), f"model=={r.model!r} -> auroc")
    else:
        MISSING.append(rel(mc))

    # Ablation
    s = "Signal ablation (care gap, LR)"
    ab = RES / "ablation_table.csv"
    for cfg in ["all (MAIN_FEATURES)", "patient_reported only", "medication only", "appointments only",
                "context only", "all minus patient_reported", "all minus prior-gap items",
                "all minus medication", "all minus appointments"]:
        cols = {"auroc_pooled_oof": f"{cfg}: AUROC"}
        if cfg != "all (MAIN_FEATURES)":
            cols.update({"delta_auroc_vs_ref": f"{cfg}: delta vs all", "delta_ci_lo": f"{cfg}: delta CI low",
                         "delta_ci_hi": f"{cfg}: delta CI high"})
        CSV(s, ab, f"model=='lr' and config=={cfg!r}", cols)
    abs_ = RES / "ablation_summary.json"
    J(s, "Ablation LR params", abs_, "models.lr")
    J(s, "Share of year-2 cases without a year-1 care/Rx gap", abs_,
      "case_stats.share_of_y2_cases_without_y1_care_rx_gap")

    # Communication null result
    s = "Communication sub-model (Panel 24)"
    ct = RES / "communication_table.csv"
    for pop in ["Panel 24, everyone", "Panel 24 responders, refit"]:
        CSV(s, ct, f"population=={pop!r} and model=='lr' and config=='MAIN + communication (P24_FEATURES)'",
            {"delta_auroc_vs_ref": f"{pop}: adding communication, delta AUROC",
             "delta_ci_lo": f"{pop}: delta CI low", "delta_ci_hi": f"{pop}: delta CI high"})
        CSV(s, ct, f"population=={pop!r} and model=='lr' and config=='communication only'",
            {"auroc_mean": f"{pop}: communication-only AUROC"})

    # Fairness
    s = "Fairness (care gap, top-15% flag)"
    fg = RES / "fairness_gaps.csv"
    if fg.exists():
        for r in pd.read_csv(fg).itertuples():
            add(s, f"{r.attribute}: TPR range (max {r.max_tpr_group} / min {r.min_tpr_group})", r.tpr_range,
                rel(fg), f"attribute=={r.attribute!r} -> tpr_range")
            add(s, f"{r.attribute}: AUROC range", r.auroc_range, rel(fg), f"attribute=={r.attribute!r} -> auroc_range")
    else:
        MISSING.append(rel(fg))
    CSV(s, RES / "fairness_table.csv", "attribute=='Age group' and group=='0-17'",
        {"auroc": "Children 0-17: AUROC", "tpr": "Children 0-17: sensitivity at top-15% flag"})

    # Age scope
    s = "Age scope (all ages vs adults only)"
    asj = RES / "age_scope.json"
    if asj.exists():
        a = json.loads(asj.read_text())
        for i, r in enumerate(a["subgroup"]):
            if r["group"] in ("children <18", "adults 18+", "adults 65+"):
                for col in ("auroc", "auroc_lo", "auroc_hi"):
                    add(s, f"{r['model']}, {r['group']}: {col}", r[col], rel(asj), f"subgroup.{i}.{col}")
        for i, r in enumerate(a["flag"]):
            for col in ("children_flagged", "all_ppv", "adult_sensitivity"):
                add(s, f"{r['group']}: {col}", r[col], rel(asj), f"flag.{i}.{col}")
        for i, r in enumerate(a["retrain"]):
            for col in ("auroc_diff", "auroc_diff_lo", "auroc_diff_hi"):
                add(s, f"{r['model']}, adult-only retrain: {col}", r[col], rel(asj), f"retrain.{i}.{col}")
    else:
        MISSING.append(rel(asj))

    # Top drivers
    s = "Top drivers"
    gi = RES / "shap_global_importance.csv"
    if gi.exists():
        g = pd.read_csv(gi)
        g = g[~g.demographic].sort_values("mean_abs_shap", ascending=False).head(5)
        for i, r in enumerate(g.itertuples(), 1):
            add(s, f"Care gap #{i} (mean abs SHAP, non-demographic): {r.label}", r.mean_abs_shap, rel(gi),
                f"feature=={r.feature!r} -> mean_abs_shap")
    else:
        MISSING.append(rel(gi))
    nd = ART / "need_drivers.parquet"
    if nd.exists():
        d = pd.read_parquet(nd)
        top = d[d["rank"] == 1].groupby(["feature", "label"]).size().sort_values(ascending=False).head(5)
        n = d.DUPERSID.nunique()
        for i, ((f, lab), cnt) in enumerate(top.items(), 1):
            add(s, f"Needs care #{i} (share of persons where it is the rank-1 driver): {lab}", round(cnt / n, 4),
                rel(nd), f"rank==1 & feature=={f!r}: count/persons")
    else:
        MISSING.append(rel(nd))

    # Priority groups (dashboard logic)
    s = "Priority groups (dashboard)"
    po = ART / "patient_outputs.parquet"
    try:
        from app.dashboard_data import PRIORITY_ORDER, add_priority
        if po.exists():
            vc = add_priority(pd.read_parquet(po)).priority.value_counts()
            for lab in PRIORITY_ORDER:
                add(s, lab, int(vc.get(lab, 0)), rel(po), "app.dashboard_data.add_priority -> priority counts")
        else:
            MISSING.append(rel(po))
    except ImportError as e:
        MISSING.append(f"app.dashboard_data.add_priority not importable ({e})")

    write(ROWS, MISSING)
    print(f"froze {len(ROWS)} numbers; missing sources: {len(MISSING)}")
    for m in MISSING:
        print("  MISSING", m)


def fmt(v):
    if isinstance(v, float):
        return (f"{v:.4f}".rstrip("0").rstrip(".") or "0") if abs(v) < 100 else f"{v:,.1f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, (dict, list)):
        return json.dumps(v)
    return str(v)


def write(rows, missing):
    now = datetime.now().isoformat(timespec="seconds")
    sources = sorted({r["source"] for r in rows})
    mtimes = {s: datetime.fromtimestamp((ROOT / s).stat().st_mtime).isoformat(timespec="seconds") for s in sources}
    (RES / "final_results.json").write_text(json.dumps(
        {"generated_at": now, "rows": rows, "missing": missing, "source_modified": mtimes}, indent=2, default=str))
    L = ["# CARE-Lens final results (frozen)", "",
         f"*Generated by `src/freeze_results.py` on {now}. Every value is read from the listed file and key; "
         "nothing is typed in. Re-run `python run_all.py --only freeze` after any pipeline change.*", "",
         "| # | Section | Metric | Value | Source | Key |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        L.append(f"| {i} | {r['section']} | {r['metric'].replace('|', '/')} | {fmt(r['value'])} | `{r['source']}` | "
                 f"`{str(r['key']).replace('|', '/')}` |")
    L += ["", "## Source files (last modified)", "", "| File | Modified |", "|---|---|",
          *[f"| `{s}` | {m} |" for s, m in mtimes.items()]]
    if missing:
        L += ["", "## Missing sources", "", *[f"- {m}" for m in missing]]
    (RES / "final_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
