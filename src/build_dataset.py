"""Build the CARE-Lens analytic dataset from MEPS (Panel 24 + Panel 25 longitudinal + Rx files).

Steps (each logged with row counts to data/processed/cleaning_log.json):
  1. Load Panel 24 (h225, 2019-2020) and Panel 25 (h234, 2020-2021) longitudinal files.
  2. Keep persons in scope in both years (YEARIND == 1).
  3. Keep persons with a valid year-2 outcome (answered >= 1 of the four year-2 gap items).
  4. Recode MEPS reserved codes (-1 inapplicable, -7 refused, -8 don't know, -15 can't compute) to missing.
  5. Recode yes/no items (1 = yes, 2 = no) to 1/0.
  6. Aggregate year-1 prescription fills per person (h213a = 2019 for P24, h220a = 2020 for P25)
     and merge on DUPERSID.
  7. Harmonize names across panels, stack, add PANEL, weights and survey design variables.

Usage: python src/build_dataset.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

PANELS = {  # panel -> (longitudinal file, year-1 Rx file, year-1 calendar year)
    24: ("h225", "h213a", 2019),
    25: ("h234", "h220a", 2020),
}
LABEL_ITEMS = ["DLAYCA4", "AFRDCA4", "DLAYPM4", "AFRDPM4"]
# Year-2 care use (outcome only, never a feature): office, outpatient, ER, inpatient, Rx fills
USE_ITEMS_Y2 = ["OBTOTVY2", "OPTOTVY2", "ERTOTY2", "IPDISY2", "RXTOTY2"]

# variable -> (CARE-Lens signal group, description, type)
VARS = {
    # 1. patient-provider communication (year-1 SAQ; Panel 24 only, not fielded in Panel 25 year 1)
    "ADEXPL2": ("communication", "Provider explained things understandably (1 never-4 always)", "ordinal"),
    "ADLIST2": ("communication", "Provider listened carefully (1-4)", "ordinal"),
    "ADRESP2": ("communication", "Provider showed respect (1-4)", "ordinal"),
    "ADPRTM2": ("communication", "Provider spent enough time (1-4)", "ordinal"),
    "ADINST2": ("communication", "Provider gave specific instructions (yes/no)", "binary"),
    # 2. medication adherence
    "DLAYPM2": ("medication", "Delayed getting prescription medicines, year 1", "binary"),
    "AFRDPM2": ("medication", "Could not afford prescription medicines, year 1", "binary"),
    "RXTOTY1": ("medication", "Number of prescription fills incl. refills, year 1", "count"),
    "RX_FILLS_Y1": ("medication", "Rx fill records in Prescribed Medicines file, year 1", "count"),
    "RX_DRUGS_Y1": ("medication", "Distinct drugs filled, year 1", "count"),
    "RX_DAYSUP_Y1": ("medication", "Total days of supply (valid fills), year 1", "count"),
    "RX_COVER_Y1": ("medication", "Days-supply coverage proxy = days supply / (365 x drugs), capped at 1", "continuous"),
    # 3. follow-up / appointment activity
    "HAVEUS2": ("appointments", "Has a usual source of care, year 1", "binary"),
    "OBTOTVY1": ("appointments", "Office-based visits, year 1", "count"),
    "OPTOTVY1": ("appointments", "Outpatient visits, year 1", "count"),
    "ERTOTY1": ("appointments", "Emergency room visits, year 1", "count"),
    "IPDISY1": ("appointments", "Inpatient discharges, year 1", "count"),
    # 4. patient-reported status and concerns
    "DLAYCA2": ("patient_reported", "Delayed getting medical care, year 1", "binary"),
    "AFRDCA2": ("patient_reported", "Could not afford medical care, year 1", "binary"),
    "DLAYDN2": ("patient_reported", "Delayed dental care, year 1", "binary"),
    "AFRDDN2": ("patient_reported", "Could not afford dental care, year 1", "binary"),
    "RTHLTH2": ("patient_reported", "Perceived health status (1 excellent-5 poor)", "ordinal"),
    "MNHLTH2": ("patient_reported", "Perceived mental health (1 excellent-5 poor)", "ordinal"),
    "ADGENH2": ("patient_reported", "SAQ general health, adults (1-5)", "ordinal"),
    "K6SUM2": ("patient_reported", "Kessler-6 psychological distress score (0-24), adults", "count"),
    "PHQ22": ("patient_reported", "PHQ-2 depression screen score (0-6), adults", "count"),
    "UNABLE1": ("patient_reported", "Unable to work/school due to illness, year 1", "binary"),
    # context: demographics, SES, coverage, chronic condition
    "AGEY1X": ("context", "Age at end of year 1", "continuous"),
    "SEX": ("context", "Sex (1 male, 2 female)", "categorical"),
    "RACETHX": ("context", "Race/ethnicity (5 groups)", "categorical"),
    "REGIONY1": ("context", "Census region, year 1", "categorical"),
    "MARRYY1X": ("context", "Marital status, year 1", "categorical"),
    "EDUCYR": ("context", "Years of education", "continuous"),
    "POVCATY1": ("context", "Family income as % of poverty line (1 poor-5 high)", "categorical"),
    "TTLPY1X": ("context", "Person total income, year 1 (negative = losses)", "continuous"),
    "INSCOVY1": ("context", "Insurance (1 any private, 2 public only, 3 uninsured)", "categorical"),
    "HIBPDXY1": ("context", "Ever diagnosed with high blood pressure", "binary"),
}
BINARY = [v for v, (_, _, t) in VARS.items() if t == "binary"]
NO_MASK = {"TTLPY1X"}  # negative income is a real value, not a reserved code
RX_DERIVED = ["RX_FILLS_Y1", "RX_DRUGS_Y1", "RX_DAYSUP_Y1", "RX_COVER_Y1"]
KEEP_IDS = ["DUPERSID", "DUID", "PANEL", "LONGWT", "VARSTR", "VARPSU"]


def rx_features(rx_file: str, panel: int) -> pd.DataFrame:
    rx = pd.read_parquet(INTERIM / f"{rx_file}.parquet",
                         columns=["DUPERSID", "PANEL", "RXDRGNAM", "RXDAYSUP"])
    rx = rx[rx.PANEL == panel]
    daysup = rx.RXDAYSUP.where(rx.RXDAYSUP.between(1, 365))  # -8/-15 or >365 = unusable
    g = rx.assign(DAYSUP=daysup).groupby("DUPERSID")
    f = pd.DataFrame({
        "RX_FILLS_Y1": g.size(),
        "RX_DRUGS_Y1": g.RXDRGNAM.nunique(),
        "RX_DAYSUP_Y1": g.DAYSUP.sum(min_count=1),
    })
    f["RX_COVER_Y1"] = (f.RX_DAYSUP_Y1 / (365 * f.RX_DRUGS_Y1)).clip(upper=1)
    return f.reset_index()


def build_panel(panel: int, log: list) -> pd.DataFrame:
    long_file, rx_file, yr1 = PANELS[panel]
    base_vars = [v for v in VARS if v not in RX_DERIVED]
    cols = pq.read_schema(INTERIM / f"{long_file}.parquet").names
    present = [v for v in base_vars if v in cols]
    d = pd.read_parquet(INTERIM / f"{long_file}.parquet",
                        columns=KEEP_IDS + ["YEARIND"] + present + LABEL_ITEMS + USE_ITEMS_Y2)
    step = lambda name, df: log.append({"panel": panel, "step": name, "persons": int(len(df))})

    step("1. raw longitudinal file", d)
    d = d[d.YEARIND == 1]
    step("2. in scope both years (YEARIND=1)", d)
    d = d[d[LABEL_ITEMS].isin([1, 2]).any(axis=1)].copy()
    step("3. valid year-2 outcome", d)

    # outcome: any delayed / unaffordable medical care or prescription medicine in year 2
    lab = d[LABEL_ITEMS]
    d["CARE_GAP_Y2"] = (lab == 1).any(axis=1).astype(int)
    for item in LABEL_ITEMS:  # keep components for EDA (1/0/NaN)
        d[f"Y2_{item}"] = lab[item].map({1: 1, 2: 0})

    # second outcome: used any care in year 2 (any visit, ER visit, hospital stay or Rx fill)
    use = d[USE_ITEMS_Y2].mask(d[USE_ITEMS_Y2] < 0)
    d[[f"Y2_{u}" for u in USE_ITEMS_Y2]] = use.to_numpy()
    d["USES_CARE_Y2"] = (use > 0).any(axis=1).astype(int)

    mask_cols = [v for v in present if v not in NO_MASK]
    d[mask_cols] = d[mask_cols].mask(d[mask_cols] < 0)
    for v in [b for b in BINARY if b in d]:
        d[v] = d[v].map({1: 1, 2: 0})
    for v in [v for v in VARS if v not in d and v not in RX_DERIVED]:
        d[v] = np.nan  # variable not fielded in this panel

    rx = rx_features(rx_file, panel)
    d = d.merge(rx, on="DUPERSID", how="left")
    # no fill records = no prescriptions that year (MEPS PMED lists every reported fill)
    d[["RX_FILLS_Y1", "RX_DRUGS_Y1"]] = d[["RX_FILLS_Y1", "RX_DRUGS_Y1"]].fillna(0)
    step("4. after merging year-1 Rx fills", d)
    d["YEAR1"] = yr1
    return d.drop(columns=["YEARIND"] + LABEL_ITEMS + USE_ITEMS_Y2)


def main():
    log = []
    df = pd.concat([build_panel(p, log) for p in PANELS], ignore_index=True)
    assert df.DUPERSID.is_unique, "person appears in both panels"
    cols = (KEEP_IDS + ["YEAR1"] + list(VARS) + ["CARE_GAP_Y2"] + [f"Y2_{i}" for i in LABEL_ITEMS]
            + ["USES_CARE_Y2"] + [f"Y2_{u}" for u in USE_ITEMS_Y2])
    df = df[cols]
    df.to_parquet(OUT / "care_lens_analytic.parquet", index=False)
    df.to_csv(OUT / "care_lens_analytic.csv", index=False)

    dd = pd.DataFrame([
        {"variable": v, "signal": s, "description": desc, "type": t,
         "missing_pct_P24": round(df.loc[df.PANEL == 24, v].isna().mean() * 100, 1),
         "missing_pct_P25": round(df.loc[df.PANEL == 25, v].isna().mean() * 100, 1)}
        for v, (s, desc, t) in VARS.items()])
    dd.to_csv(OUT / "data_dictionary.csv", index=False)

    summary = {
        "log": log,
        "final_persons": int(len(df)),
        "households": int(df.DUID.nunique()),
        "positives": int(df.CARE_GAP_Y2.sum()),
        "prevalence": round(float(df.CARE_GAP_Y2.mean()), 4),
        "weighted_prevalence": round(float(np.average(df.CARE_GAP_Y2, weights=df.LONGWT)), 4),
        "uses_care_y2": int(df.USES_CARE_Y2.sum()),
        "uses_care_rate": round(float(df.USES_CARE_Y2.mean()), 4),
        "uses_care_weighted_rate": round(float(np.average(df.USES_CARE_Y2, weights=df.LONGWT)), 4),
        "n_features": len(VARS),
    }
    (OUT / "cleaning_log.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
