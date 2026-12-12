"""Exploratory data analysis on the CARE-Lens analytic dataset.

Writes figures to reports/progress/eda/ and every number used in the report/slides to
reports/progress/eda/eda_facts.json, so nothing in the write-up is typed by hand.
Usage: python src/eda.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "progress" / "eda"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(ROOT / "data" / "processed" / "care_lens_analytic.parquet")
dd = pd.read_csv(ROOT / "data" / "processed" / "data_dictionary.csv")

GOLD, BLACK, GREY = "#E5A823", "#222222", "#9A9A9A"
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})
facts = {}
pct = lambda s: round(float(s.mean()) * 100, 1)
y = "CARE_GAP_Y2"

# --- 1. outcome by panel + components ------------------------------------------------------
facts["by_panel"] = {int(p): {"n": int(len(g)), "positives": int(g[y].sum()), "prev_pct": pct(g[y])}
                     for p, g in df.groupby("PANEL")}
comp = {c.replace("Y2_", ""): pct(df[c].dropna()) for c in df.columns if c.startswith("Y2_")}
facts["label_components_pct"] = comp

# --- 2. year-1 gap -> year-2 gap persistence -------------------------------------------------
df["GAP_Y1"] = df[["DLAYCA2", "AFRDCA2", "DLAYPM2", "AFRDPM2"]].max(axis=1)
t = df.dropna(subset=["GAP_Y1"]).groupby("GAP_Y1")[y].agg(["size", "mean"])
facts["persistence"] = {"gap_y1_pct": pct(df.GAP_Y1.dropna()),
                        "prev_if_no_gap_y1": round(t.loc[0, "mean"] * 100, 1),
                        "prev_if_gap_y1": round(t.loc[1, "mean"] * 100, 1),
                        "n_gap_y1": int(t.loc[1, "size"]),
                        # missing year-1 answer counted as "no gap", same rule as experiments/ablation.py
                        "share_of_y2_cases_new": round(float(((df[y] == 1) & (df.GAP_Y1.fillna(0) == 0)).sum()
                                                             / df[y].sum()) * 100, 1)}

# --- 3. prevalence by subgroup ---------------------------------------------------------------
groups = {
    "INSCOVY1": {1: "Any private", 2: "Public only", 3: "Uninsured"},
    "POVCATY1": {1: "Poor", 2: "Near poor", 3: "Low income", 4: "Middle", 5: "High"},
    "RTHLTH2": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    "HAVEUS2": {1: "Has usual source", 0: "No usual source"},
}
df["AGE_GRP"] = pd.cut(df.AGEY1X, [-1, 17, 34, 49, 64, 120], labels=["0-17", "18-34", "35-49", "50-64", "65+"])
facts["by_group"] = {}
for v, labels in groups.items():
    s = df.groupby(v)[y].agg(["size", "mean"])
    facts["by_group"][v] = {labels[int(k)]: {"n": int(r["size"]), "prev_pct": round(r["mean"] * 100, 1)}
                            for k, r in s.iterrows() if int(k) in labels}
s = df.groupby("AGE_GRP", observed=True)[y].agg(["size", "mean"])
facts["by_group"]["AGE_GRP"] = {str(k): {"n": int(r["size"]), "prev_pct": round(r["mean"] * 100, 1)}
                                for k, r in s.iterrows()}

# --- 4. data quality ------------------------------------------------------------------------
facts["adults_pct"] = pct(df.AGEY1X >= 18)
facts["rx"] = {"any_fill_pct": pct(df.RX_FILLS_Y1 > 0),
               "median_fills_users": float(df.loc[df.RX_FILLS_Y1 > 0, "RX_FILLS_Y1"].median()),
               "fills_vs_RXTOTY1_corr": round(float(df[["RX_FILLS_Y1", "RXTOTY1"]].corr().iloc[0, 1]), 3),
               "users_missing_daysup_pct": pct(df.loc[df.RX_FILLS_Y1 > 0, "RX_DAYSUP_Y1"].isna())}
for f, yr in [("h213a", 2019), ("h220a", 2020)]:
    r = pd.read_parquet(ROOT / "data" / "interim" / f"{f}.parquet", columns=["RXBEGMM", "RXDAYSUP"])
    facts["rx"][f"{f}_fill_rows"] = int(len(r))
    facts["rx"][f"{f}_start_month_suppressed_pct"] = pct(r.RXBEGMM < 0)
    facts["rx"][f"{f}_daysup_invalid_pct"] = pct(~r.RXDAYSUP.between(1, 365))
miss = dd.set_index("variable")[["signal", "missing_pct_P24", "missing_pct_P25"]]
facts["missing_top"] = miss.sort_values("missing_pct_P25", ascending=False).head(10).reset_index().to_dict("records")

# --- 5. communication (Panel 24 only) --------------------------------------------------------
p24 = df[df.PANEL == 24].copy()
p24["COMM_LOW"] = (p24[["ADEXPL2", "ADLIST2", "ADRESP2", "ADPRTM2"]].min(axis=1) <= 2).astype(float)
p24.loc[p24.ADEXPL2.isna(), "COMM_LOW"] = np.nan
c = p24.dropna(subset=["COMM_LOW"]).groupby("COMM_LOW")[y].agg(["size", "mean"])
facts["communication_p24"] = {"answered_n": int(c["size"].sum()),
                              "prev_if_good_comm": round(c.loc[0, "mean"] * 100, 1),
                              "prev_if_poor_comm": round(c.loc[1, "mean"] * 100, 1),
                              "n_poor_comm": int(c.loc[1, "size"])}

# --- 6. preliminary per-signal AUROC (logistic regression, household-grouped 5-fold) ---------
signals = dd.groupby("signal")["variable"].apply(list).to_dict()
sets = {s: v for s, v in signals.items() if s != "context"}
sets["context only"] = signals["context"]
sets["all four signals + context"] = dd.variable.tolist()


def grouped_auc(cols, data):
    X, yy, g = data[cols].to_numpy(float), data[y].to_numpy(), data.DUID.to_numpy()
    aucs = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, yy, g):
        m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(max_iter=2000))
        m.fit(X[tr], yy[tr])
        aucs.append(roc_auc_score(yy[te], m.predict_proba(X[te])[:, 1]))
    return round(float(np.mean(aucs)), 3), round(float(np.std(aucs)), 3)


facts["signal_auroc_pooled"] = {k: grouped_auc(v, df) for k, v in sets.items() if k != "communication"}
facts["signal_auroc_p24"] = {k: grouped_auc(v, p24) for k, v in sets.items()}
facts["signal_auroc_p24"]["all minus communication"] = grouped_auc(
    [v for v in dd.variable if v not in signals["communication"]], p24)

# --- figures ---------------------------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


log = json.loads((ROOT / "data" / "processed" / "cleaning_log.json").read_text())
fig, ax = plt.subplots(figsize=(7, 3.2))
steps = pd.DataFrame(log["log"]).pivot(index="step", columns="panel", values="persons").iloc[:3]
steps.plot.barh(ax=ax, color=[GOLD, BLACK], width=0.7)
ax.invert_yaxis(); ax.set_xlabel("Persons"); ax.set_ylabel("")
for cont in ax.containers:
    ax.bar_label(cont, fmt="{:,.0f}", padding=3, fontsize=9)
ax.legend(title="Panel", frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.set_title("Cleaning funnel", loc="left", fontweight="bold")
save(fig, "fig1_funnel.png")

fig, ax = plt.subplots(figsize=(6, 3.2))
vals = [facts["persistence"]["prev_if_no_gap_y1"], facts["persistence"]["prev_if_gap_y1"]]
b = ax.bar(["No gap in year 1", "Gap in year 1"], vals, color=[GREY, GOLD])
ax.bar_label(b, fmt="%.1f%%"); ax.set_ylabel("% with care gap in year 2")
ax.set_title("Care gaps persist", loc="left", fontweight="bold")
save(fig, "fig2_persistence.png")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, v, ttl in [(axes[0], "INSCOVY1", "By insurance"), (axes[1], "RTHLTH2", "By self-rated health")]:
    d = facts["by_group"][v]
    b = ax.bar(list(d), [x["prev_pct"] for x in d.values()], color=GOLD)
    ax.bar_label(b, fmt="%.1f%%", fontsize=9); ax.set_title(ttl, loc="left", fontweight="bold")
    ax.tick_params(axis="x", labelsize=9)
axes[0].set_ylabel("% with care gap in year 2")
save(fig, "fig3_subgroups.png")

fig, ax = plt.subplots(figsize=(7, 3.6))
m = miss.sort_values("missing_pct_P25", ascending=False).head(12)
m[["missing_pct_P24", "missing_pct_P25"]].plot.barh(ax=ax, color=[GOLD, BLACK], width=0.75)
ax.invert_yaxis(); ax.set_xlabel("% missing"); ax.legend(["Panel 24", "Panel 25"], frameon=False)
ax.set_title("Most-missing variables", loc="left", fontweight="bold")
save(fig, "fig4_missing.png")

(OUT / "eda_facts.json").write_text(json.dumps(facts, indent=2, default=str))
print(json.dumps(facts, indent=2, default=str))
