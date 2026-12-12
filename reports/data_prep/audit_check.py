"""Independent audit of the CARE-Lens cleaning report.
Re-derives all numbers from raw MEPS parquet files (data/interim) without importing src/build_dataset.py.
Usage: python reports/data_prep/audit_check.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "interim"
PROC = ROOT / "data" / "processed"
OUT = {}

def say(k, v):
    OUT[k] = v
    print(f"{k}: {v}")

# ---- 1. raw sizes ----
for f in ["h225", "h234", "h213a", "h220a"]:
    md = pq.read_metadata(RAW / f"{f}.parquet")
    say(f"raw_{f}", (md.num_rows, md.num_columns))

LAB = ["DLAYCA4", "AFRDCA4", "DLAYPM4", "AFRDPM4"]
FEATS = ["ADEXPL2", "ADLIST2", "ADRESP2", "ADPRTM2", "ADINST2", "DLAYPM2", "AFRDPM2", "RXTOTY1",
         "RX_FILLS_Y1", "RX_DRUGS_Y1", "RX_DAYSUP_Y1", "RX_COVER_Y1", "HAVEUS2", "OBTOTVY1", "OPTOTVY1",
         "ERTOTY1", "IPDISY1", "DLAYCA2", "AFRDCA2", "DLAYDN2", "AFRDDN2", "RTHLTH2", "MNHLTH2", "ADGENH2",
         "K6SUM2", "PHQ22", "UNABLE1", "AGEY1X", "SEX", "RACETHX", "REGIONY1", "MARRYY1X", "EDUCYR",
         "POVCATY1", "TTLPY1X", "INSCOVY1", "HIBPDXY1"]
YESNO = ["ADINST2", "DLAYPM2", "AFRDPM2", "HAVEUS2", "DLAYCA2", "AFRDCA2", "DLAYDN2", "AFRDDN2",
         "UNABLE1", "HIBPDXY1"]
RXD = ["RX_FILLS_Y1", "RX_DRUGS_Y1", "RX_DAYSUP_Y1", "RX_COVER_Y1"]

panels = {}
rxq = {}
for pnl, lf, rf in [(24, "h225", "h213a"), (25, "h234", "h220a")]:
    df = pd.read_parquet(RAW / f"{lf}.parquet")
    say(f"P{pnl}_comm_cols_present", [c for c in ["ADEXPL2", "ADLIST2", "ADRESP2", "ADPRTM2", "ADINST2"] if c in df])
    df = df[df["YEARIND"] == 1]
    say(f"P{pnl}_after_yearind", len(df))
    n0 = len(df)
    ok = np.zeros(len(df), bool)
    for c in LAB:
        ok |= df[c].isin([1, 2]).to_numpy()
    df = df.loc[ok].copy()
    say(f"P{pnl}_after_outcome", len(df)); say(f"P{pnl}_dropped_outcome", n0 - len(df))
    y = np.zeros(len(df), int)
    for c in LAB:
        y |= (df[c] == 1).to_numpy().astype(int)
    out = pd.DataFrame({"DUPERSID": df.DUPERSID.values, "DUID": df.DUID.values,
                        "LONGWT": df.LONGWT.values, "CARE_GAP_Y2": y, "PANEL": pnl})
    for v in FEATS:
        if v in RXD:
            continue
        if v not in df:
            out[v] = np.nan; continue
        s = df[v].astype(float).to_numpy()
        if v != "TTLPY1X":
            s = np.where(s < 0, np.nan, s)
        if v in YESNO:
            s = np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan))
        out[v] = s
    out["RXTOTY1_RAW"] = df.RXTOTY1.values
    # ---- Rx ----
    rx = pd.read_parquet(RAW / f"{rf}.parquet", columns=["DUPERSID", "PANEL", "RXDRGNAM", "RXDAYSUP", "RXBEGMM"])
    rxq[rf] = {"rows": len(rx), "RXBEGMM_neg_pct": round((rx.RXBEGMM < 0).mean() * 100, 1),
               "RXDAYSUP_out_pct": round((~rx.RXDAYSUP.between(1, 365)).mean() * 100, 1),
               "panel_counts": rx.PANEL.value_counts().to_dict()}
    rp = rx[rx.PANEL == pnl].copy()
    rxq[rf]["rows_in_panel"] = len(rp)
    rp["DS"] = rp.RXDAYSUP.where((rp.RXDAYSUP >= 1) & (rp.RXDAYSUP <= 365))
    agg = {}
    for pid, g in rp.groupby("DUPERSID"):
        nd = g.RXDRGNAM.nunique()
        ds = g.DS.sum() if g.DS.notna().any() else np.nan
        agg[pid] = (len(g), nd, ds)
    a = pd.DataFrame.from_dict(agg, orient="index", columns=["RX_FILLS_Y1", "RX_DRUGS_Y1", "RX_DAYSUP_Y1"])
    a["RX_COVER_Y1"] = np.minimum(a.RX_DAYSUP_Y1 / (365 * a.RX_DRUGS_Y1), 1)
    nb = len(out)
    out = out.merge(a, left_on="DUPERSID", right_index=True, how="left")
    say(f"P{pnl}_rows_unchanged_by_join", nb == len(out))
    out[["RX_FILLS_Y1", "RX_DRUGS_Y1"]] = out[["RX_FILLS_Y1", "RX_DRUGS_Y1"]].fillna(0)
    rxq[rf]["rx_persons_not_in_cohort"] = int((~a.index.isin(out.DUPERSID)).sum())
    panels[pnl] = out

for k, v in rxq.items():
    say(f"rxq_{k}", v)

A = pd.concat(panels.values(), ignore_index=True)
say("final_persons", len(A))
say("dupersid_unique", A.DUPERSID.is_unique)
say("dupersid_overlap_panels", len(set(panels[24].DUPERSID) & set(panels[25].DUPERSID)))
say("households_DUID", A.DUID.nunique())
say("households_PANEL_DUID", A[["PANEL", "DUID"]].drop_duplicates().shape[0])
say("positives", int(A.CARE_GAP_Y2.sum()))
say("prevalence_pct", round(A.CARE_GAP_Y2.mean() * 100, 2))
say("weighted_prev_pct", round(np.average(A.CARE_GAP_Y2, weights=A.LONGWT) * 100, 2))
say("zero_LONGWT", int((A.LONGWT == 0).sum()))
for p in (24, 25):
    s = A[A.PANEL == p]
    say(f"P{p}_positives", int(s.CARE_GAP_Y2.sum())); say(f"P{p}_prev_pct", round(s.CARE_GAP_Y2.mean() * 100, 2))

# ---- 7. Rx fills vs RXTOTY1 ----
r = A.RXTOTY1_RAW
say("rxtot_exact_agree_pct", round((A.RX_FILLS_Y1 == r).mean() * 100, 2))
say("rxtot_n_disagree", int((A.RX_FILLS_Y1 != r).sum()))
say("rxtot_corr", round(np.corrcoef(A.RX_FILLS_Y1, r)[0, 1], 6))
say("rxtot_negative_raw", int((r < 0).sum()))
say("pct_with_fill", round((A.RX_FILLS_Y1 > 0).mean() * 100, 2))
for p in (24, 25):
    say(f"P{p}_pct_with_fill", round((A.loc[A.PANEL == p, "RX_FILLS_Y1"] > 0).mean() * 100, 2))

# ---- 9. missingness ----
for v in ["ADEXPL2", "ADLIST2", "ADRESP2", "ADPRTM2", "ADINST2", "UNABLE1", "ADGENH2", "K6SUM2", "PHQ22"]:
    say(f"miss_{v}", {p: round(A.loc[A.PANEL == p, v].isna().mean() * 100, 1) for p in (24, 25)}
        | {"pooled": round(A[v].isna().mean() * 100, 1)})
say("adult_pct", round((A.AGEY1X >= 18).mean() * 100, 2))
say("age_missing", int(A.AGEY1X.isna().sum()))

# ---- 10. hospital stays ----
say("ipdis_pos_pooled_pct", round((A.IPDISY1 > 0).mean() * 100, 2))
for p in (24, 25):
    say(f"P{p}_ipdis_pos_pct", round((A.loc[A.PANEL == p, "IPDISY1"] > 0).mean() * 100, 2))

# ---- 11 + processed file comparison ----
P = pd.read_parquet(PROC / "care_lens_analytic.parquet")
say("processed_shape", P.shape)
say("processed_columns", list(P.columns))
nonfeat = {"DUPERSID", "DUID", "PANEL", "LONGWT", "VARSTR", "VARPSU", "YEAR1", "CARE_GAP_Y2",
           "Y2_DLAYCA4", "Y2_AFRDCA4", "Y2_DLAYPM4", "Y2_AFRDPM4"}
pf = [c for c in P.columns if c not in nonfeat]
say("processed_feature_cols", (len(pf), pf))
say("feature_set_equals_audit", set(pf) == set(FEATS))
say("suspicious_y2_features", [c for c in pf if c.endswith("4") or "Y2" in c or c.endswith("42") or c.endswith("53")])
P = P.set_index("DUPERSID"); Ai = A.set_index("DUPERSID")
say("same_person_set", set(P.index) == set(Ai.index))
Ai = Ai.loc[P.index]
diffs = {}
for v in ["CARE_GAP_Y2", "LONGWT", "PANEL", "DUID"] + FEATS:
    a, b = Ai[v], P[v]
    eq = (a.astype(float).values == b.astype(float).values) | (a.isna().values & b.isna().values)
    if not np.isclose(a.astype(float).fillna(-9e9), b.astype(float).fillna(-9e9), rtol=1e-9).all() and not eq.all():
        diffs[v] = int((~eq).sum())
say("processed_vs_audit_mismatching_cols", diffs)
