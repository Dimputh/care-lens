"""Model-agnostic SHAP explanations for the CARE-Lens pipeline + human-readable driver text.

How it works
------------
The fitted artifact is Pipeline([("prep", ColumnTransformer), ("model", estimator)]).
1. X (original 30 features) is transformed with the fitted "prep" step.
2. The "model" step is explained in the transformed space with the most faithful fast explainer:
     * linear model (coef_)                -> shap.LinearExplainer, Independent masker, ~500-row background
     * LightGBM / XGBoost / CatBoost / RF  -> shap.TreeExplainer (tree_path_dependent, all rows)
     * CalibratedClassifierCV              -> each inner base estimator explained as above, then averaged
     * Voting/Stacking/anything else       -> vectorised permutation SHAP on the ORIGINAL features
                                              through the whole pipeline (log-odds; Monte-Carlo)
3. Transformed columns are mapped back to ORIGINAL features: a feature's SHAP = its scaled-value column
   + its missing-indicator column (numeric) or the sum of its one-hot columns (categorical).
   Because SHAP values are additive, the grouped values still sum to f(x) - base_value.

Units: SHAP values are in LOG-ODDS of CARE_GAP_Y2 (the model's margin) for linear and boosted-tree
models. sklearn RandomForest/ExtraTrees TreeExplainer output is in PROBABILITY units; `Explanation.units`
records which one applies. With LinearExplainer the base value is the mean model margin over the
background sample (interventional / feature-independence SHAP).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

TREE_MODULES = ("lightgbm", "xgboost", "catboost", "sklearn.ensemble")
LINEAR_BG_N = 500
import os
# 25 bg rows (50 passes) gave only 67% rank-1 driver agreement between seeds on a soft-voting model;
# 100 rows (200 passes) halves the Monte-Carlo noise (~25 min for 15,382 rows; run in the background).
GENERIC_BG_N = int(os.environ.get("CARELENS_GENERIC_BG", 100))  # generic fallback background rows (x2 orderings)


# ----------------------------------------------------------------------------------------------
# Column mapping: transformed -> original feature
# ----------------------------------------------------------------------------------------------
def transformed_to_original(prep, features) -> list[str]:
    """For every output column of the fitted ColumnTransformer return the original feature it came from."""
    names = list(prep.get_feature_names_out())
    cats = sorted([f for f in features if f in C.CATEGORICAL], key=len, reverse=True)
    feats = set(features)
    out = []
    for n in names:
        if n in feats:                                   # numeric scaled value
            out.append(n)
        elif n.startswith("missingindicator_") and n[len("missingindicator_"):] in feats:
            out.append(n[len("missingindicator_"):])
        else:                                            # one-hot  CAT_<level>
            match = next((c for c in cats if n.startswith(c + "_")), None)
            if match is None:
                raise ValueError(f"cannot map transformed column {n!r} to an original feature")
            out.append(match)
    return out


def group_matrix(col_to_feat, features) -> np.ndarray:
    """(n_transformed x n_features) 0/1 matrix M so that shap_original = shap_transformed @ M."""
    idx = {f: i for i, f in enumerate(features)}
    M = np.zeros((len(col_to_feat), len(features)))
    for j, f in enumerate(col_to_feat):
        M[j, idx[f]] = 1.0
    return M


# ----------------------------------------------------------------------------------------------
# Explainer dispatch
# ----------------------------------------------------------------------------------------------
@dataclass
class Explanation:
    values: pd.DataFrame          # n x original features (SHAP)
    base_value: float
    units: str                    # "log-odds" | "probability"
    method: str
    model_output: np.ndarray      # model margin in the same units, for additivity checks
    seconds: float = 0.0
    notes: list = field(default_factory=list)
    explains_final_output: bool = True   # False when SHAP explains a pre-calibration base-model margin


def _is_linear(m) -> bool:
    return hasattr(m, "coef_") and hasattr(m, "intercept_") and not hasattr(m, "estimators_")


def _is_tree(m) -> bool:
    mod = type(m).__module__
    return any(mod.startswith(t) for t in TREE_MODULES) and type(m).__name__ in {
        "LGBMClassifier", "XGBClassifier", "CatBoostClassifier", "RandomForestClassifier",
        "ExtraTreesClassifier", "GradientBoostingClassifier"}


def _tree_units(m) -> str:
    return "probability" if type(m).__name__ in {"RandomForestClassifier", "ExtraTreesClassifier"} else "log-odds"


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def margin(m, Xt, units: str) -> np.ndarray:
    """Model output in explanation units (log-odds margin or probability)."""
    if units == "probability":
        return m.predict_proba(Xt)[:, 1]
    if hasattr(m, "decision_function") and _is_linear(m):
        return m.decision_function(Xt)
    name = type(m).__name__
    if name == "LGBMClassifier":
        return m.predict(Xt, raw_score=True)
    if name == "XGBClassifier":
        return m.predict(Xt, output_margin=True)
    if name == "CatBoostClassifier":
        return m.predict(Xt, prediction_type="RawFormulaVal")
    return _logit(m.predict_proba(Xt)[:, 1])


def _binary_shap(sv, ev):
    """Normalise shap outputs for binary classifiers to (n, p) values and a scalar base value."""
    if isinstance(sv, list):
        sv = sv[1] if len(sv) == 2 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:                                     # (n, p, n_classes)
        sv = sv[:, :, 1]
    ev = np.atleast_1d(np.asarray(ev, float))
    ev = float(ev[1] if ev.size == 2 else ev[0])
    return sv, ev


APPROX_TREES = os.environ.get("CARELENS_TREE_APPROX", "0") == "1"
TREE_JOBS = int(os.environ.get("CARELENS_TREE_JOBS", 4))   # project rule: n_jobs <= 4


def _is_deep_forest(m) -> bool:
    """sklearn forests grow deep trees: exact TreeSHAP is O(trees x leaves x depth^2) per row, so we
    parallelise over row chunks (e.g. 500 trees x ~400 leaves x depth 23 ~ 0.18 s/row single-core)."""
    return type(m).__name__ in {"RandomForestClassifier", "ExtraTreesClassifier"}


def _shap_chunk(ex, Xc):
    return ex.shap_values(Xc, check_additivity=False)


def _parallel_tree_shap(ex, Xt):
    from joblib import Parallel, delayed
    t = time.time()
    first = _binary_shap(ex.shap_values(Xt[:100], check_additivity=False), ex.expected_value)[0]
    per_row = (time.time() - t) / 100
    print(f"  TreeSHAP ~{per_row:.3f}s/row single-core -> est. {per_row * len(Xt) / TREE_JOBS / 60:.1f} min "
          f"on {TREE_JOBS} processes", flush=True)
    chunks = np.array_split(np.arange(100, len(Xt)), TREE_JOBS * 4)
    parts = Parallel(n_jobs=TREE_JOBS, backend="loky")(delayed(_shap_chunk)(ex, Xt[c]) for c in chunks)
    parts = [_binary_shap(p, ex.expected_value)[0] for p in parts]
    return np.vstack([first] + parts)


def _explain_estimator(m, Xt, seed):
    """Explain one estimator on the transformed matrix. Returns (values, base, units, method)."""
    import shap
    if _is_linear(m):
        rng = np.random.default_rng(seed)
        bg = Xt[rng.choice(len(Xt), min(LINEAR_BG_N, len(Xt)), replace=False)]
        ex = shap.LinearExplainer(m, shap.maskers.Independent(bg, max_samples=len(bg)))
        sv, ev = _binary_shap(ex.shap_values(Xt), ex.expected_value)
        return sv, ev, "log-odds", f"LinearExplainer (Independent masker, background n={len(bg)})"
    if _is_tree(m):
        try:
            ex = shap.TreeExplainer(m, feature_perturbation="tree_path_dependent")
            if APPROX_TREES:
                sv = ex.shap_values(Xt, check_additivity=False, approximate=True)
                how = "Saabas approximation (CARELENS_TREE_APPROX=1; additive, not exact Shapley)"
            elif _is_deep_forest(m) and len(Xt) > 2000:
                sv = _parallel_tree_shap(ex, Xt)
                how = f"tree_path_dependent, all rows, {TREE_JOBS} processes"
            else:
                sv = ex.shap_values(Xt, check_additivity=False)
                how = "tree_path_dependent, all rows"
            sv, ev = _binary_shap(sv, ex.expected_value)
        except Exception as e:  # unsupported tree type -> caller falls back to the generic explainer
            print(f"TreeExplainer failed for {type(m).__name__}: {e!r}; using generic fallback")
            return None
        return sv, ev, _tree_units(m), f"TreeExplainer ({type(m).__name__}, {how})"
    return None


def explain_pipeline(pipe, X: pd.DataFrame, seed: int = C.SEED) -> Explanation:
    """SHAP for a fitted prep+model Pipeline, aggregated back to the original features of X."""
    t0 = time.time()
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    features = list(X.columns)
    Xt = np.asarray(prep.transform(X), dtype=float)
    M = group_matrix(transformed_to_original(prep, features), features)
    notes = []

    res = _explain_estimator(model, Xt, seed)
    if res is not None:
        sv, ev, units, method = res
        out = margin(model, Xt, units)
    elif hasattr(model, "calibrated_classifiers_"):
        # CalibratedClassifierCV: explain each fold's base estimator and average (base-model margin).
        parts = []
        for cc in model.calibrated_classifiers_:
            base = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            r = _explain_estimator(base, Xt, seed)
            if r is None:
                parts = None
                break
            parts.append((r, margin(base, Xt, r[2])))
        if parts:
            sv = np.mean([p[0][0] for p in parts], axis=0)
            ev = float(np.mean([p[0][1] for p in parts]))
            units, method = parts[0][0][2], f"CalibratedClassifierCV -> mean of {len(parts)} x {parts[0][0][3]}"
            out = np.mean([p[1] for p in parts], axis=0)
            notes.append("SHAP explains the uncalibrated base-model margin; calibration is a monotone "
                         "post-hoc map, so driver ranking/direction are preserved but values are pre-calibration.")
        else:
            return _explain_generic(pipe, X, seed, t0)
    else:
        return _explain_generic(pipe, X, seed, t0)

    vals = pd.DataFrame(np.asarray(sv) @ M, columns=features, index=X.index)
    return Explanation(vals, ev, units, method, np.asarray(out, float), time.time() - t0, notes,
                       explains_final_output=not hasattr(model, "calibrated_classifiers_"))


def _explain_generic(pipe, X, seed, t0, n_bg: int = None, n_perm: int = 2) -> Explanation:
    """Fallback for any model (Voting/Stacking/unknown): vectorised interventional permutation SHAP on the
    ORIGINAL features through the full pipeline, in log-odds.

    For each background row b and each of `n_perm` random feature orderings (antithetic pairs: an ordering
    and its reverse), features are switched one by one from b's value to the person's value and the change
    in logit(predict_proba) is credited to that feature. Each pass is exactly additive
    (sum = f(x) - f(b)), so the average is exactly additive with base_value = mean_b f(b). This equals
    shap's PermutationExplainer estimator, but is vectorised over all persons (few, large predict calls).
    Exact for additive models; Monte-Carlo approximation otherwise (error shrinks with n_bg x n_perm).
    """
    features = list(X.columns)
    n_bg = n_bg or GENERIC_BG_N
    rng = np.random.default_rng(seed)
    bg = X.iloc[rng.choice(len(X), min(n_bg, len(X)), replace=False)].to_numpy(float)
    xa = X.to_numpy(float)
    dtypes = X.dtypes.to_dict()
    int_cols = [c for c, d in dtypes.items() if pd.api.types.is_integer_dtype(d)]

    def f(a):
        df = pd.DataFrame(a, columns=features, index=X.index)
        if int_cols:
            df[int_cols] = df[int_cols].astype("int64")  # values come from x or bg rows, never NaN here
        return _logit(pipe.predict_proba(df)[:, 1])

    fx = f(xa)
    phi = np.zeros_like(xa)
    base_vals = []
    p = len(features)
    passes = 0
    for b in range(len(bg)):
        z0 = np.broadcast_to(bg[b], xa.shape).copy()
        f_bg = f(z0)
        base_vals.append(float(f_bg[0]))
        perm = rng.permutation(p)
        for order in [perm, perm[::-1]][:max(1, n_perm)]:
            z = z0.copy()
            prev = f_bg
            for j in order:
                z[:, j] = xa[:, j]
                cur = f(z)
                phi[:, j] += cur - prev
                prev = cur
            passes += 1
    phi /= passes
    vals = pd.DataFrame(phi, columns=features, index=X.index)
    return Explanation(vals, float(np.mean(base_vals)), "log-odds",
                       f"Generic interventional permutation SHAP on original features "
                       f"(background n={len(bg)}, {passes} passes, model={type(pipe.named_steps['model']).__name__})",
                       fx, time.time() - t0,
                       ["Generic fallback (no exact explainer for this model type): Monte-Carlo SHAP; additivity "
                        "is exact by construction, individual values carry sampling noise."])


# ----------------------------------------------------------------------------------------------
# Human-readable values (codes verified against MEPS HC-225 / HC-234 longitudinal codebooks;
# binaries were recoded 1 = Yes, 0 = No in build_dataset.py from MEPS 1 = Yes, 2 = No).
# ----------------------------------------------------------------------------------------------
HEALTH_5 = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}

# Binary features: (text when 1, text when 0)
BINARY_TEXT = {
    "DLAYPM2": ("Delayed getting prescription medicines because of cost in year 1",
                "Did not delay prescription medicines because of cost in year 1"),
    "AFRDPM2": ("Could not afford needed prescription medicines in year 1",
                "Able to afford prescription medicines in year 1"),
    "HAVEUS2": ("Has a usual source of care", "No usual source of care"),
    "DLAYCA2": ("Delayed medical care because of cost in year 1",
                "Did not delay medical care because of cost in year 1"),
    "AFRDCA2": ("Could not afford needed medical care in year 1",
                "Able to afford medical care in year 1"),
    "DLAYDN2": ("Delayed dental care because of cost in year 1",
                "Did not delay dental care because of cost in year 1"),
    "AFRDDN2": ("Could not afford needed dental care in year 1",
                "Able to afford dental care in year 1"),
    # asked of adults only; data.load_analytic fills children with 0 (AGE_CHILD carries the child effect)
    "HIBPDXY1": ("Diagnosed with high blood pressure", "No high blood pressure diagnosis"),
    "AGE_CHILD": ("Child (under 18)", "Adult (18 or older)"),
    "AGE_65PLUS": ("Age 65 or older (Medicare age)", "Under age 65"),
}

CODED = {
    "RTHLTH2": {k: f"Self-rated physical health: {v}" for k, v in HEALTH_5.items()},
    "MNHLTH2": {k: f"Self-rated mental health: {v}" for k, v in HEALTH_5.items()},
    "ADGENH2": {k: f"Adult self-survey general health: {v}" for k, v in HEALTH_5.items()},
    "SEX": {1: "Male", 2: "Female"},
    "RACETHX": {1: "Hispanic", 2: "Non-Hispanic White", 3: "Non-Hispanic Black", 4: "Non-Hispanic Asian",
                5: "Non-Hispanic other or multiple races"},
    "REGIONY1": {1: "Lives in the Northeast", 2: "Lives in the Midwest", 3: "Lives in the South",
                 4: "Lives in the West"},
    "MARRYY1X": {1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated", 5: "Never married",
                 6: "Under age 16 (marital status not applicable)"},
    "POVCATY1": {1: "Family income: Poor (<100% FPL)", 2: "Family income: Near poor (100-124% FPL)",
                 3: "Family income: Low (125-199% FPL)", 4: "Family income: Middle (200-399% FPL)",
                 5: "Family income: High (400%+ FPL)"},
    "INSCOVY1": {1: "Any private insurance", 2: "Public insurance only", 3: "Uninsured"},
}
for _f, (_yes, _no) in BINARY_TEXT.items():
    CODED[_f] = {1: _yes, 0: _no}


def _n(v, one, many):
    v = int(round(v))
    return f"{v:,} {one if v == 1 else many}"


def _k6(v):
    lvl = "serious distress" if v >= 13 else "moderate distress" if v >= 5 else "low distress"
    return f"Psychological distress (K6) score {int(v)} of 24 ({lvl})"


def _phq(v):
    return f"Depression screen (PHQ-2) score {int(v)} of 6" + (" (positive screen)" if v >= 3 else "")


def _age(v):
    v = int(v)
    if v >= 85:
        return "Age 85 or older"
    return "Under 1 year old" if v == 0 else f"Age {v}"


def _educ(v):
    v = int(v)
    return {0: "No schooling or kindergarten only", 12: "12 years of education (high school)",
            16: "16 years of education (4 years of college)",
            17: "17+ years of education (graduate study)"}.get(v, f"{v} years of education")


def _income(v):
    if v < 0:
        return f"Net personal income loss of ${-v:,.0f} in year 1"
    return "No personal income in year 1" if v == 0 else f"Personal income ${v:,.0f} in year 1"


NUMERIC_TEXT = {
    "RXTOTY1": lambda v: (_n(v, "prescription fill", "prescription fills") + " (incl. refills) in year 1")
    if v > 0 else "No prescription fills in year 1",
    "RX_DRUGS_Y1": lambda v: (_n(v, "distinct prescription drug", "distinct prescription drugs") + " in year 1")
    if v > 0 else "No prescription drugs in year 1",
    "RX_DAYSUP_Y1": lambda v: f"{v:,.0f} total days of medication supply in year 1",
    "RX_COVER_Y1": lambda v: f"Medication supply covered {v:.0%} of the year per drug",
    "OBTOTVY1": lambda v: (_n(v, "office visit", "office visits") + " in year 1") if v > 0
    else "No office visits in year 1",
    "OPTOTVY1": lambda v: (_n(v, "outpatient visit", "outpatient visits") + " in year 1") if v > 0
    else "No outpatient visits in year 1",
    "ERTOTY1": lambda v: (_n(v, "emergency room visit", "emergency room visits") + " in year 1") if v > 0
    else "No emergency room visits in year 1",
    "IPDISY1": lambda v: (_n(v, "hospital stay", "hospital stays") + " in year 1") if v > 0
    else "No hospital stays in year 1",
    "K6SUM2": _k6,
    "PHQ22": _phq,
    "AGEY1X": _age,
    "EDUCYR": _educ,
    "TTLPY1X": _income,
}

MISSING_TEXT = {
    "RX_DAYSUP_Y1": "No days-supply recorded (no fills or supply not reported)",
    "RX_COVER_Y1": "Medication coverage not computable (no fills or supply not reported)",
    "ADGENH2": "General health not reported (adult self-survey not completed)",
    "K6SUM2": "Distress score not reported (adult self-survey not completed)",
    "PHQ22": "Depression screen not reported (adult self-survey not completed)",
    "HIBPDXY1": "Blood pressure history not reported",
    "EDUCYR": "Education not reported",
    "HAVEUS2": "Usual source of care not reported",
}

# Every MAIN feature -> dict of code labels (discrete) or a formatter callable (counts/continuous).
VALUE_LABELS = {**CODED, **NUMERIC_TEXT}
_missing_vl = [f for f in C.MAIN_FEATURES if f not in VALUE_LABELS]
assert not _missing_vl, f"VALUE_LABELS missing {_missing_vl}"


def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v)


def describe(feature: str, raw_value) -> str:
    """Plain-English description of one feature value (e.g. OBTOTVY1=4 -> '4 office visits in year 1')."""
    if _isna(raw_value):
        if feature in MISSING_TEXT:
            return MISSING_TEXT[feature]
        lab = C.DESCRIPTIONS.get(feature, feature)
        return f"Not reported (no answer to: {lab[0].lower() + lab[1:]})"
    v = float(raw_value)
    lab = VALUE_LABELS.get(feature)
    if isinstance(lab, dict):
        key = int(round(v))
        if key in lab:
            return lab[key]
        return f"{C.DESCRIPTIONS.get(feature, feature)}: code {key}"
    if callable(lab):
        return lab(v)
    return f"{C.DESCRIPTIONS.get(feature, feature)}: {v:g}"


def direction_of(shap_value: float) -> str:
    return "raises risk" if shap_value > 0 else "lowers risk"


def driver_sentence(feature: str, raw_value, direction: str) -> str:
    """One faithful sentence for a driver, e.g.
    'Delayed medical care because of cost in year 1 - raises the predicted care-gap risk.'"""
    verb = {"raises risk": "raises", "lowers risk": "lowers"}.get(direction, direction)
    return f"{describe(feature, raw_value)} - {verb} the predicted care-gap risk."


# ----------------------------------------------------------------------------------------------
# Per-patient drivers (contract table)
# ----------------------------------------------------------------------------------------------
# Fixed demographics are NOT eligible as per-patient drivers. Reasons: (1) clinical usefulness - "Adult" or
# "Age 52" cannot be acted on and, being relative to the population average, appear in almost everyone's
# top 5 (e.g. AGE_CHILD="Adult" was a top-5 driver for 15,017 / 15,382 people); (2) fairness/appropriateness -
# a provider note must not present race, sex or similar as a *reason* for review. They stay in the model,
# in shap_values.parquet and in global importance; their summed contribution is reported per person in
# `demographic_shap_total` so nothing is hidden. SES, insurance, education, income and HIBPDXY1 stay eligible.
DEMOGRAPHIC_FEATURES = ("AGEY1X", "AGE_CHILD", "AGE_65PLUS", "SEX", "RACETHX", "REGIONY1", "MARRYY1X")

DRIVER_COLUMNS = ["DUPERSID", "rank", "feature", "label", "signal", "value_raw", "value_text", "shap",
                  "direction", "demographic_shap_total"]


def top_drivers(shap_df: pd.DataFrame, X: pd.DataFrame, ids, k: int = 5,
                exclude=DEMOGRAPHIC_FEATURES) -> pd.DataFrame:
    """Top-k NON-demographic features per person by |SHAP| (DRIVER_COLUMNS contract format), plus the
    person's summed SHAP of the excluded demographic features."""
    excl = [f for f in shap_df.columns if f in set(exclude)]
    demo_total = shap_df[excl].sum(axis=1).to_numpy(float) if excl else np.zeros(len(shap_df))
    shap_df = shap_df.drop(columns=excl)
    feats = list(shap_df.columns)
    S = shap_df.to_numpy(float)
    order = np.argsort(-np.abs(S), axis=1, kind="stable")[:, :k]
    n = len(S)
    rows_i = np.repeat(np.arange(n), k)
    cols_j = order.ravel()
    Xv = X[feats].to_numpy(float)
    f_names = np.asarray(feats)[cols_j]
    raw = Xv[rows_i, cols_j]
    sh = S[rows_i, cols_j]
    # cache text per (feature, value)
    cache = {}

    def txt(f, v):
        key = (f, None if np.isnan(v) else float(v))
        if key not in cache:
            cache[key] = describe(f, v)
        return cache[key]

    df = pd.DataFrame({
        "DUPERSID": np.asarray(ids)[rows_i],
        "rank": np.tile(np.arange(1, k + 1), n).astype("int64"),
        "feature": f_names,
        "label": [C.DESCRIPTIONS.get(f, f) for f in f_names],
        "signal": [C.signal_of(f) for f in f_names],
        "value_raw": raw.astype(float),
        "value_text": [txt(f, v) for f, v in zip(f_names, raw)],
        "shap": sh.astype(float),
        "direction": np.where(sh > 0, "raises risk", "lowers risk"),
        "demographic_shap_total": demo_total[rows_i],
    })
    return df[DRIVER_COLUMNS]
