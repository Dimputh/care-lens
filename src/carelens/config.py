"""Single source of truth for paths, feature sets and experiment settings.

Every other module imports from here so that feature choices and the CV scheme cannot drift apart.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "care_lens_analytic.parquet"
DICT_PATH = ROOT / "data" / "processed" / "data_dictionary.csv"
ARTIFACTS = ROOT / "artifacts"          # trained model + per-person outputs (contract between modules)
RESULTS = ROOT / "reports" / "results"  # tables and figures for the report
for _p in (ARTIFACTS, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
TARGET = "CARE_GAP_Y2"
GROUP = "DUID"        # household: the CV grouping unit (family members share answers)
WEIGHT = "LONGWT"     # MEPS longitudinal person weight
ID = "DUPERSID"
LEAKAGE_COLS = ["Y2_DLAYCA4", "Y2_AFRDCA4", "Y2_DLAYPM4", "Y2_AFRDPM4"]  # label parts: never features
# Primary output: needs care in year 2 = used any care (visit, ER, hospital stay or Rx fill) in year 2
NEED_TARGET = "USES_CARE_Y2"
LEAKAGE_COLS += ["Y2_OBTOTVY2", "Y2_OPTOTVY2", "Y2_ERTOTY2", "Y2_IPDISY2", "Y2_RXTOTY2", NEED_TARGET]
# Care-gap review list is adults only: gap AUROC in children is 0.62 vs 0.81 in adults
# (reports/results/age_scope.md). Children still get the needs-care output and a gap score, never a gap flag.
GAP_LIST_MIN_AGE = 18

_dd = pd.read_csv(DICT_PATH)
DESCRIPTIONS = dict(zip(_dd.variable, _dd.description))
SIGNALS = _dd.groupby("signal")["variable"].apply(list).to_dict()

# Features removed after the data audit (reports/data_prep/audit.md)
DROPPED = {
    "UNABLE1": "about 90% missing (asked of a small subset only)",
    "RX_FILLS_Y1": "identical to MEPS RXTOTY1 for every person",
}
COMMUNICATION = SIGNALS["communication"]  # fielded in Panel 24 year 1 only

# Engineered in data.load_analytic. Age risk is non-monotone (children 2.4%, ages 18-64 ~11-12%, 65+ 6.9%);
# without explicit flags the model learned "child" from the missing indicator of adult-only questions
# (HIBPDXY1 became the #1 SHAP driver while adds ~nothing among adults).
DERIVED = {
    "AGE_CHILD": "Child (under 18) at end of year 1",
    "AGE_65PLUS": "Age 65 or older at end of year 1 (Medicare age)",
}
DESCRIPTIONS.update(DERIVED)
SIGNALS["context"] = SIGNALS["context"] + list(DERIVED)

# Main model: both panels, no communication items (100% missing in Panel 25)
MAIN_FEATURES = [v for v in _dd.variable if v not in DROPPED and v not in COMMUNICATION] + list(DERIVED)
# Panel 24 side model: main features + communication
P24_FEATURES = MAIN_FEATURES + COMMUNICATION

CATEGORICAL = ["SEX", "RACETHX", "REGIONY1", "MARRYY1X", "POVCATY1", "INSCOVY1"]

SIGNAL_LABELS = {
    "communication": "Communication",
    "medication": "Medication",
    "appointments": "Appointments",
    "patient_reported": "Patient-reported",
    "context": "Background",
}


def signal_of(feature: str) -> str:
    for s, feats in SIGNALS.items():
        if feature in feats:
            return s
    return "context"
