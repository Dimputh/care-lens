"""Deterministic, pure-Python tools the review-note agent can call.

Every fact an LLM is allowed to state about a patient comes out of one of these five tools:

    get_risk_context(patient_id)                     BOTH model outputs: needs-care probability + call
                                                     (primary), care-gap risk, percentile, threshold, flag
                                                     (secondary), the priority group and the urgency rule
    get_need_drivers(patient_id)                     top needs-care model drivers (need_drivers.parquet)
    get_risk_drivers(patient_id)                     top care-gap model drivers (patient_drivers.parquet)
    get_patient_profile(patient_id)                  key year-1 facts in plain words
    get_playbook_actions(patient_id, driver_features) the priority-group action + playbook actions whose
                                                     triggers match the cited care-gap drivers

The same functions back the offline generator and the verifier, so the three can never disagree
about what "the patient's data" is.
"""
from __future__ import annotations

import json
import math
import operator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import config as C

PLAYBOOK_PATH = Path(__file__).with_name("playbook.json")
DRIVERS_PATH = C.ARTIFACTS / "patient_drivers.parquet"
OOF_PATH = C.ARTIFACTS / "oof_predictions.parquet"
META_PATH = C.ARTIFACTS / "model_meta.json"
OUTPUTS_PATH = C.ARTIFACTS / "patient_outputs.parquet"      # both models, one row per person
NEED_DRIVERS_PATH = C.ARTIFACTS / "need_drivers.parquet"
NEED_META_PATH = C.ARTIFACTS / "need_meta.json"

# Same labels and rule as app/dashboard_data.add_priority (needs_care x care_gap_flag).
PRIORITY_ORDER = ["High need + gap risk", "Gap risk only", "Needs care, low gap risk", "Low priority"]
PRIORITY_RULE = ("High need + gap risk = needs-care call yes AND care-gap flag; Gap risk only = care-gap flag "
                 "only; Needs care, low gap risk = needs-care call only; Low priority = neither")
NEED_DIRECTION = {"raises risk": "raises need", "lowers risk": "lowers need",
                  "raises need": "raises need", "lowers need": "lowers need"}


def priority_group(needs_care, gap_flag) -> str:
    need, gap = bool(needs_care), bool(gap_flag)
    if need and gap:
        return PRIORITY_ORDER[0]
    if gap:
        return PRIORITY_ORDER[1]
    if need:
        return PRIORITY_ORDER[2]
    return PRIORITY_ORDER[3]


def need_call_text(needs_care) -> str:
    return "likely needs care" if bool(needs_care) else "unlikely to need care"


def priority_action(playbook: dict, group: str) -> dict | None:
    return next((a for a in playbook.get("priority_actions", []) if a["group"] == group), None)

# ----------------------------------------------------------------------------- value formatting
_YES_NO = {"DLAYPM2", "AFRDPM2", "HAVEUS2", "DLAYCA2", "AFRDCA2", "DLAYDN2", "AFRDDN2", "HIBPDXY1",
           "UNABLE1", "ADINST2"} | set(getattr(C, "DERIVED", {}))   # engineered 0/1 flags
_HEALTH5 = {1: "excellent", 2: "very good", 3: "good", 4: "fair", 5: "poor"}
_CODES = {
    "INSCOVY1": {1: "any private insurance", 2: "public insurance only", 3: "uninsured"},
    "POVCATY1": {1: "poor (below 100% of poverty line)", 2: "near poor (100-124%)", 3: "low income (125-199%)",
                 4: "middle income (200-399%)", 5: "high income (400%+)"},
    "SEX": {1: "male", 2: "female"},
    "RACETHX": {1: "Hispanic", 2: "non-Hispanic White", 3: "non-Hispanic Black", 4: "non-Hispanic Asian",
                5: "non-Hispanic other/multiple race"},
    "REGIONY1": {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"},
    "MARRYY1X": {1: "married", 2: "widowed", 3: "divorced", 4: "separated", 5: "never married",
                 6: "under 16 (not applicable)"},
    "RTHLTH2": _HEALTH5, "MNHLTH2": _HEALTH5, "ADGENH2": _HEALTH5,
}
_FREQ4 = {1: "never", 2: "sometimes", 3: "usually", 4: "always"}
for _v in ("ADEXPL2", "ADLIST2", "ADRESP2", "ADPRTM2"):
    _CODES[_v] = _FREQ4

# short plain-language names used in profile sentences
SHORT_LABELS = {
    "DLAYPM2": "Delayed prescription medicines (yr 1)",
    "AFRDPM2": "Could not afford prescription medicines (yr 1)",
    "RXTOTY1": "Prescription fills (yr 1)",
    "RX_DRUGS_Y1": "Distinct drugs filled (yr 1)",
    "RX_DAYSUP_Y1": "Total days of medication supply (yr 1)",
    "RX_COVER_Y1": "Medication days-supply coverage (yr 1)",
    "HAVEUS2": "Has a usual source of care",
    "OBTOTVY1": "Office visits (yr 1)",
    "OPTOTVY1": "Outpatient visits (yr 1)",
    "ERTOTY1": "Emergency room visits (yr 1)",
    "IPDISY1": "Hospital discharges (yr 1)",
    "DLAYCA2": "Delayed medical care (yr 1)",
    "AFRDCA2": "Could not afford medical care (yr 1)",
    "DLAYDN2": "Delayed dental care (yr 1)",
    "AFRDDN2": "Could not afford dental care (yr 1)",
    "RTHLTH2": "Self-rated health",
    "MNHLTH2": "Self-rated mental health",
    "ADGENH2": "General health (adult self-report)",
    "K6SUM2": "Kessler-6 distress score",
    "PHQ22": "PHQ-2 depression pre-screen score",
    "AGEY1X": "Age",
    "SEX": "Sex",
    "RACETHX": "Race/ethnicity",
    "REGIONY1": "Census region",
    "MARRYY1X": "Marital status",
    "EDUCYR": "Years of education",
    "POVCATY1": "Family income vs poverty line",
    "TTLPY1X": "Personal income (yr 1)",
    "INSCOVY1": "Insurance coverage (yr 1)",
    "HIBPDXY1": "Ever told they have high blood pressure",
    "AGE_CHILD": "Child (under 18)",
    "AGE_65PLUS": "Age 65 or older",
}


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (v is pd.NA)


def format_value(feature: str, raw) -> str:
    """Plain-language rendering of one raw year-1 value (deterministic)."""
    if _is_missing(raw):
        return "not reported"
    v = float(raw)
    if feature in _YES_NO:
        return "yes" if v >= 0.5 else "no"
    if feature in _CODES:
        return _CODES[feature].get(int(round(v)), f"code {int(round(v))}")
    if feature == "K6SUM2":
        return f"{int(round(v))} of 24"
    if feature == "PHQ22":
        return f"{int(round(v))} of 6"
    if feature == "RX_COVER_Y1":
        return f"{round(v * 100)}%"
    if feature == "TTLPY1X":
        return f"${int(round(v)):,}"
    if feature == "AGEY1X":
        return f"{int(round(v))} years"
    if feature == "EDUCYR":
        return f"{int(round(v))} years"
    if v.is_integer():
        return str(int(v))
    return f"{v:.2f}"


def label_of(feature: str) -> str:
    return SHORT_LABELS.get(feature) or C.DESCRIPTIONS.get(feature, feature)


def norm_id(pid) -> int:
    return int(float(pid))


# ----------------------------------------------------------------------------- feature policy
def model_features(meta: dict | None) -> list[str]:
    """Features of the production model: model_meta.json if it lists them, else config.MAIN_FEATURES."""
    return list((meta or {}).get("features") or C.MAIN_FEATURES)


def non_actionable(playbook: dict) -> set[str]:
    """Features that never trigger a specific action (demographics + every engineered DERIVED flag)."""
    return set(playbook.get("non_actionable_features", [])) | set(getattr(C, "DERIVED", {})) | never_anchor(playbook)


def never_anchor(playbook: dict) -> set[str]:
    """Features that may not anchor ANY action, not even the default GENERAL_REVIEW."""
    return set(playbook.get("protected_features", [])) | set(playbook.get("context_only_features", []))         | set(getattr(C, "DERIVED", {}))


def context_caveats(playbook: dict, driver_rows: list[dict]) -> list[str]:
    """Context notes apply only when the flag is actually set (e.g. AGE_CHILD = 1, not 'not a child')."""
    notes = playbook.get("context_notes", {})
    return [notes[r["feature"]] for r in driver_rows
            if r["feature"] in notes and not _is_missing(r.get("value_raw")) and float(r["value_raw"]) >= 0.5]


# ----------------------------------------------------------------------------- playbook
_OPS = {"==": operator.eq, "<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}


def load_playbook(path: Path = PLAYBOOK_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def trigger_holds(trigger: dict, feature: str, value_raw) -> bool:
    if trigger["feature"] == "*":
        return True
    if trigger["feature"] != feature or _is_missing(value_raw):
        return False
    return bool(_OPS[trigger["op"]](float(value_raw), float(trigger["value"])))


def match_actions(playbook: dict, drivers: list[dict]) -> list[dict]:
    """Deterministic trigger matching. Returns [{action_id, action, rationale, driver, evidence}]
    with each action linked to the highest-ranked qualifying 'raises risk' driver."""
    non_act = non_actionable(playbook)
    protected = never_anchor(playbook)
    ordered = sorted(drivers, key=lambda d: d["rank"])
    raising = [d for d in ordered if d["direction"] == "raises risk" and d["feature"] not in non_act]
    out = []
    for act in playbook["actions"]:
        if any(t["feature"] == "*" for t in act["triggers"]):
            continue
        for d in raising:
            if any(trigger_holds(t, d["feature"], d.get("value_raw")) for t in act["triggers"]):
                out.append({"action_id": act["id"], "action": act["title"], "rationale": act["rationale"],
                            "driver": d["feature"], "evidence": act.get("evidence", "")})
                break
    if not out:
        default = next((a for a in playbook["actions"] if any(t["feature"] == "*" for t in a["triggers"])), None)
        # default action needs a risk-raising anchor; protected attributes never anchor an action
        anchor = next((d for d in ordered if d["direction"] == "raises risk" and d["feature"] not in protected), None)
        if default and anchor:
            out.append({"action_id": default["id"], "action": default["title"], "rationale": default["rationale"],
                        "driver": anchor["feature"], "evidence": default.get("evidence", "")})
    # order actions by the rank of the driver they address (most important first)
    rank = {d["feature"]: d["rank"] for d in drivers}
    return sorted(out, key=lambda a: rank.get(a["driver"], 99))


# ----------------------------------------------------------------------------- data store
def urgency_rule(risk: float, threshold: float, percentile: float) -> str:
    """Deterministic triage rule shared by generator and verifier."""
    if risk >= threshold and percentile >= 95.0:
        return "high"
    if risk >= threshold:
        return "medium"
    return "low"


def linear_fallback_drivers(analytic: pd.DataFrame, ids: list[int], top_k: int = 5) -> pd.DataFrame:
    """Exact per-feature contributions for the (logistic-regression) production model, used ONLY when
    artifacts/patient_drivers.parquet has not been produced yet. contribution_j = coef_j * (x_j - mean_j)
    in the model's transformed space (= linear SHAP with independent features), summed back to the
    original feature (one-hot levels and missing-indicators are merged)."""
    import joblib
    model = joblib.load(C.ARTIFACTS / "model.joblib")
    meta = json.loads(META_PATH.read_text())
    feats = model_features(meta)
    prep, clf = model.named_steps["prep"], model.named_steps["model"]
    if not hasattr(clf, "coef_"):
        raise RuntimeError("patient_drivers.parquet is missing and the production model is not linear; "
                           "run the explainability step first (linear fallback needs a logistic model).")
    names = list(prep.get_feature_names_out())
    Xall = prep.transform(analytic[feats])
    mu = Xall.mean(axis=0)
    sub = analytic[analytic[C.ID].astype("int64").isin(ids)]
    Xs = prep.transform(sub[feats])
    contrib = (Xs - mu) * clf.coef_[0]

    def orig(n):
        if n.startswith("missingindicator_"):
            return n[len("missingindicator_"):]
        if n in feats:
            return n
        for f in C.CATEGORICAL:
            if n.startswith(f + "_"):
                return f
        return n
    owners = [orig(n) for n in names]
    rows = []
    for i, (_, r) in enumerate(sub.iterrows()):
        agg: dict[str, float] = {}
        for j, f in enumerate(owners):
            agg[f] = agg.get(f, 0.0) + float(contrib[i, j])
        top = sorted(agg.items(), key=lambda kv: -abs(kv[1]))[:top_k]
        for k, (f, s) in enumerate(top, 1):
            raw = r[f]
            rows.append({C.ID: int(r[C.ID]), "rank": k, "feature": f, "label": label_of(f),
                         "signal": C.signal_of(f), "value_raw": None if _is_missing(raw) else float(raw),
                         "value_text": format_value(f, raw), "shap": s,
                         "direction": "raises risk" if s > 0 else "lowers risk"})
    return pd.DataFrame(rows)


@dataclass
class PatientStore:
    """In-memory view of everything the tools may read. Tests inject small frames directly."""
    oof: pd.DataFrame | None = None
    analytic: pd.DataFrame | None = None
    drivers: pd.DataFrame | None = None
    meta: dict | None = None
    playbook: dict | None = None
    outputs: pd.DataFrame | None = None        # patient_outputs.parquet (needs-care columns)
    need_drivers: pd.DataFrame | None = None   # need_drivers.parquet
    need_meta: dict | None = None              # need_meta.json
    load_need: bool = True                     # False: never read the primary-model files from disk
    drivers_source: str = "artifacts/patient_drivers.parquet"
    _fallback_cache: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.oof is None:
            self.oof = pd.read_parquet(OOF_PATH)
        self.oof = self.oof.assign(**{C.ID: self.oof[C.ID].astype("int64")})
        if self.meta is None:
            self.meta = json.loads(META_PATH.read_text())
        if self.analytic is None:
            from ..data import load_analytic
            self.analytic = load_analytic()
        self.analytic = self.analytic.assign(**{C.ID: self.analytic[C.ID].astype("int64")})
        if self.drivers is None and DRIVERS_PATH.exists():
            self.drivers = pd.read_parquet(DRIVERS_PATH)
        if self.drivers is not None:
            self.drivers = self.drivers.assign(**{C.ID: self.drivers[C.ID].astype("int64")})
        else:
            self.drivers_source = "linear-fallback (patient_drivers.parquet missing)"
        if self.playbook is None:
            self.playbook = load_playbook()
        if self.load_need:
            if self.outputs is None and OUTPUTS_PATH.exists():
                self.outputs = pd.read_parquet(OUTPUTS_PATH)
            if self.need_drivers is None and NEED_DRIVERS_PATH.exists():
                self.need_drivers = pd.read_parquet(NEED_DRIVERS_PATH)
            if self.need_meta is None and NEED_META_PATH.exists():
                self.need_meta = json.loads(NEED_META_PATH.read_text())
        for name in ("outputs", "need_drivers"):
            df = getattr(self, name)
            if df is not None:
                setattr(self, name, df.assign(**{C.ID: df[C.ID].astype("int64")}))

    @property
    def need_threshold(self) -> float | None:
        m = self.need_meta or {}
        t = m.get("decision_threshold", m.get("threshold"))
        return None if t is None else float(t)

    @property
    def has_need(self) -> bool:
        return (self.outputs is not None and "needs_care_prob" in self.outputs
                and self.need_threshold is not None)

    @cached_property
    def _need_idx(self) -> pd.DataFrame | None:
        if not self.has_need:
            return None
        return self.outputs.drop_duplicates(C.ID).set_index(C.ID)

    def need_context(self, pid) -> dict | None:
        """Primary-model output for one person, or None when the needs-care artifacts are absent."""
        idx = self._need_idx
        pid = norm_id(pid)
        if idx is None or pid not in idx.index or _is_missing(idx.loc[pid, "needs_care_prob"]):
            return None
        prob = round(float(idx.loc[pid, "needs_care_prob"]), 4)
        thr = round(self.need_threshold, 4)
        call = int(float(idx.loc[pid, "needs_care_prob"]) >= self.need_threshold)
        return {"needs_care_prob": prob, "needs_care_pct_text": f"{round(prob * 100)}%", "needs_care": call,
                "needs_care_call": need_call_text(call), "need_threshold": thr,
                "need_threshold_pct_text": f"{round(thr * 100)}%",
                "need_base_rate": round(float((self.need_meta or {}).get("cv", {}).get("prevalence", 0) or 0), 3)}

    def need_driver_rows(self, pid) -> list[dict]:
        if self.need_drivers is None:
            return []
        d = self.need_drivers[self.need_drivers[C.ID] == norm_id(pid)].sort_values("rank")
        out = []
        for r in d.to_dict("records"):
            vr = r.get("value_raw")
            shap = float(r["shap"])
            dirn = NEED_DIRECTION.get(r.get("direction"), "raises need" if shap > 0 else "lowers need")
            out.append({"rank": int(r["rank"]), "feature": r["feature"],
                        "label": r.get("label") or label_of(r["feature"]),
                        "signal": r.get("signal") or C.signal_of(r["feature"]),
                        "value_raw": None if _is_missing(vr) else _to_float(vr),
                        "value_text": str(r["value_text"]), "shap": round(shap, 4), "direction": dirn})
        return out

    @cached_property
    def _oof_idx(self) -> pd.DataFrame:
        o = self.oof.set_index(C.ID)
        o["percentile"] = self.oof.set_index(C.ID)["risk"].rank(pct=True, method="max") * 100
        return o

    @cached_property
    def _analytic_idx(self) -> pd.DataFrame:
        return self.analytic.set_index(C.ID)

    def has(self, pid) -> bool:
        return norm_id(pid) in self._oof_idx.index

    def driver_rows(self, pid) -> list[dict]:
        pid = norm_id(pid)
        if self.drivers is not None:
            d = self.drivers[self.drivers[C.ID] == pid]
        else:
            if pid not in self._fallback_cache:
                self._fallback_cache[pid] = linear_fallback_drivers(self.analytic, [pid])
            d = self._fallback_cache[pid]
        d = d.sort_values("rank")
        out = []
        for r in d.to_dict("records"):
            vr = r.get("value_raw")
            out.append({"rank": int(r["rank"]), "feature": r["feature"], "label": r.get("label") or label_of(r["feature"]),
                        "signal": r.get("signal") or C.signal_of(r["feature"]),
                        "value_raw": None if _is_missing(vr) else _to_float(vr),
                        "value_text": str(r["value_text"]), "shap": round(float(r["shap"]), 4),
                        "direction": r["direction"]})
        return out

    def prefetch_fallback(self, ids: list[int]):
        """Batch-compute fallback drivers (much faster than one transform per patient)."""
        if self.drivers is not None:
            return
        need = [norm_id(i) for i in ids if norm_id(i) not in self._fallback_cache]
        if need:
            df = linear_fallback_drivers(self.analytic, need)
            for pid, g in df.groupby(C.ID):
                self._fallback_cache[int(pid)] = g


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


# ----------------------------------------------------------------------------- the four tools
class ToolError(ValueError):
    pass


def get_patient_profile(store: PatientStore, patient_id) -> dict:
    pid = norm_id(patient_id)
    if pid not in store._analytic_idx.index:
        raise ToolError(f"unknown patient_id {patient_id}")
    row = store._analytic_idx.loc[pid]
    facts = []
    for f in model_features(store.meta):
        if f not in row.index:
            continue
        facts.append({"feature": f, "label": label_of(f), "signal": C.signal_of(f),
                      "value_text": format_value(f, row[f])})
    return {"patient_id": str(pid), "panel": int(row["PANEL"]),
            "survey_year_1": int(row["YEAR1"]) if "YEAR1" in row.index and not _is_missing(row["YEAR1"]) else None,
            "facts": facts,
            "note": "Self-reported MEPS survey answers for year 1. Not a clinical record; no diagnoses."}


def get_risk_drivers(store: PatientStore, patient_id) -> dict:
    pid = norm_id(patient_id)
    rows = store.driver_rows(pid)
    if not rows:
        raise ToolError(f"no risk drivers for patient_id {patient_id}")
    return {"patient_id": str(pid), "source": store.drivers_source,
            "drivers": [{k: r[k] for k in ("rank", "feature", "label", "signal", "value_text", "direction", "shap")}
                        for r in rows],
            "context_notes": context_caveats(store.playbook, rows),
            "context_only_features": sorted(never_anchor(store.playbook) & {r["feature"] for r in rows}),
            "note": "SHAP-style contributions to the model score: they explain the model, not the patient's causes."}


def get_playbook_actions(store: PatientStore, patient_id, driver_features: list[str]) -> dict:
    """Priority-group action first (driver ""), then care-gap driver actions. Driver-triggered actions are
    returned only when the care-gap model flags the patient: for unflagged groups the gap model gives no
    reason for cost/access outreach, so only the group action applies."""
    if isinstance(driver_features, str):         # small models send the list as text
        try:
            driver_features = json.loads(driver_features)
        except ValueError:
            driver_features = [x.strip() for x in driver_features.split(",") if x.strip()]
        if isinstance(driver_features, str):
            driver_features = [driver_features]
    pid = norm_id(patient_id)
    ctx = get_risk_context(store, pid)
    rows = store.driver_rows(pid)
    wanted = set(driver_features or [r["feature"] for r in rows])
    unknown = sorted(wanted - {r["feature"] for r in rows})
    sel = [r for r in rows if r["feature"] in wanted]
    acts = match_actions(store.playbook, sel) if ctx["flagged"] else []
    out = [{k: a[k] for k in ("action_id", "action", "rationale", "driver")} for a in acts]
    pa = priority_action(store.playbook, ctx["priority_group"]) if ctx["needs_care"] is not None else None
    if pa:
        out.insert(0, {"action_id": pa["id"], "action": pa["title"], "rationale": pa["rationale"], "driver": ""})
    return {"patient_id": str(pid), "priority_group": ctx["priority_group"], "actions": out,
            "ignored_unknown_features": unknown,
            "note": "The first action (driver '') is set by the priority group; keep it first. Driver actions "
                    "apply only when the care-gap model flags the patient."}


def get_need_drivers(store: PatientStore, patient_id) -> dict:
    pid = norm_id(patient_id)
    if not store.has(pid):
        raise ToolError(f"unknown patient_id {patient_id}")
    rows = store.need_driver_rows(pid)
    return {"patient_id": str(pid), "source": "artifacts/need_drivers.parquet" if rows else "unavailable",
            "drivers": [{k: r[k] for k in ("rank", "feature", "label", "signal", "value_text", "direction", "shap")}
                        for r in rows],
            "note": "Contributions to the needs-care (primary) model score: 'raises need' pushes the predicted "
                    "chance of using care next year up. They explain the model, not the patient's causes."}


def get_risk_context(store: PatientStore, patient_id) -> dict:
    pid = norm_id(patient_id)
    if pid not in store._oof_idx.index:
        raise ToolError(f"unknown patient_id {patient_id}")
    r = store._oof_idx.loc[pid]
    thr = float(store.meta["threshold"])
    risk = round(float(r["risk"]), 4)
    pct = round(float(r["percentile"]), 1)
    base = float(store.meta.get("cv", {}).get("prevalence", store.oof["y"].mean()))
    age = store._analytic_idx.loc[pid, "AGEY1X"] if pid in store._analytic_idx.index else np.nan
    eligible = bool(pd.isna(age) or float(age) >= C.GAP_LIST_MIN_AGE)  # gap review list is adults only
    flagged = bool(float(r["risk"]) >= thr) and eligible
    need = store.need_context(pid)
    return {"patient_id": str(pid), "risk": risk, "risk_pct_text": f"{round(risk * 100)}%",
            "risk_percentile": pct, "threshold": round(thr, 4), "threshold_pct_text": f"{round(thr * 100)}%",
            "flagged": flagged, "flag_rate": store.meta.get("flag_rate"), "base_rate": round(base, 3),
            "urgency": urgency_rule(float(r["risk"]), thr, pct),
            "urgency_rule": "high = flagged and top 5% of risk; medium = flagged; low = not flagged",
            "needs_care": need,
            "priority_group": priority_group(need["needs_care"] if need else 0, flagged),
            "priority_rule": PRIORITY_RULE,
            "note": "risk = out-of-fold probability of a care gap (delayed or unaffordable care/medicines) next "
                    "year (secondary model). needs_care = primary model: probability of using any care next year "
                    "and the yes/no call at its cut-off (null if the primary model's outputs are unavailable)."}


TOOL_FUNCS = {
    "get_patient_profile": lambda s, a: get_patient_profile(s, a["patient_id"]),
    "get_risk_drivers": lambda s, a: get_risk_drivers(s, a["patient_id"]),
    "get_need_drivers": lambda s, a: get_need_drivers(s, a["patient_id"]),
    "get_playbook_actions": lambda s, a: get_playbook_actions(s, a["patient_id"], a.get("driver_features", [])),
    "get_risk_context": lambda s, a: get_risk_context(s, a["patient_id"]),
}

_PID = {"patient_id": {"type": "string", "description": "The patient's DUPERSID, as given in the request."}}
TOOL_SCHEMAS = [
    {"name": "get_risk_context", "strict": True,
     "description": "Both model outputs for the patient: needs-care probability and yes/no call (primary model), "
                    "care-gap risk, percentile, threshold and flag (secondary model), the priority group and the "
                    "urgency level implied by the triage rule. Call this first.",
     "input_schema": {"type": "object", "properties": dict(_PID), "required": ["patient_id"],
                      "additionalProperties": False}},
    {"name": "get_need_drivers", "strict": True,
     "description": "The patient's top needs-care (primary model) drivers. The ONLY drivers you may cite in "
                    "need_drivers; copy feature, label, value_text and direction verbatim.",
     "input_schema": {"type": "object", "properties": dict(_PID), "required": ["patient_id"],
                      "additionalProperties": False}},
    {"name": "get_risk_drivers", "strict": True,
     "description": "The patient's top care-gap (secondary model) risk drivers. The ONLY drivers you may cite in "
                    "drivers; copy feature, label, value_text and direction verbatim.",
     "input_schema": {"type": "object", "properties": dict(_PID), "required": ["patient_id"],
                      "additionalProperties": False}},
    {"name": "get_patient_profile", "strict": True,
     "description": "Plain-language year-1 survey facts for the patient (self-reported; not a clinical record).",
     "input_schema": {"type": "object", "properties": dict(_PID), "required": ["patient_id"],
                      "additionalProperties": False}},
    {"name": "get_playbook_actions", "strict": True,
     "description": "The priority-group action plus evidence-informed next actions whose triggers match the "
                    "given care-gap driver features. The ONLY actions you may suggest; copy action_id, action and "
                    "driver verbatim and keep the priority-group action first.",
     "input_schema": {"type": "object",
                      "properties": {**_PID, "driver_features": {"type": "array", "items": {"type": "string"},
                                                                 "description": "Feature codes from get_risk_drivers."}},
                      "required": ["patient_id", "driver_features"], "additionalProperties": False}},
]


def run_tool(store: PatientStore, name: str, args: dict) -> dict:
    if name not in TOOL_FUNCS:
        raise ToolError(f"unknown tool {name}")
    return TOOL_FUNCS[name](store, args or {})


def known_feature_names() -> set[str]:
    return set(C.DESCRIPTIONS) | {C.TARGET} | set(C.LEAKAGE_COLS)


def json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))
