"""CARE-Lens dashboard: proactive review of patients who will need care next year and may face a gap in it.

Run:  streamlit run app/streamlit_app.py
Every page degrades gracefully: a missing artifact shows "not generated yet - run X" instead of failing.
Look and feel (tokens, CSS, chart template, HTML components) lives in app/ui.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_data as D  # noqa: E402
import ui  # noqa: E402
from ui import GAP, GRID, INK, INK_2, LOWERS, MUTED, NAVY_2, NEED, NEUTRAL, RAISES  # noqa: E402

PAGES = ["Overview", "Review queue", "Patient detail", "Live AI notes", "Model & evidence", "Data"]
DISCLAIMER = ("Decision support only; requires clinician review. CARE-Lens ranks patients for proactive "
              "outreach - it does not diagnose, and a low score does not rule out a gap in care.")

st.set_page_config(page_title="CARE-Lens", page_icon=":material/health_and_safety:", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()


# ----------------------------------------------------------------------------- cached loaders
def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return -1.0


@st.cache_data(show_spinner=False)
def _cached(kind: str, path: str, mtime: float):
    p = Path(path)
    return {"json": D.read_json, "parquet": D.read_parquet, "csv": D.read_csv,
            "jsonl": D.read_jsonl, "live_runs": D.read_live_runs, "live_tests": D.read_live_test_runs}[kind](p)


def load(kind: str, path: Path):
    """Cache keyed on path + modification time, so regenerated artifacts show up without restart."""
    return _cached(kind, str(path), _mtime(path))


def meta():
    return load("json", D.artifacts_dir() / "model_meta.json")


def oof():
    return load("parquet", D.artifacts_dir() / "oof_predictions.parquet")


def drivers():
    return load("parquet", D.artifacts_dir() / "patient_drivers.parquet")


def notes():
    return load("jsonl", D.artifacts_dir() / "review_notes.jsonl")


@st.cache_data(show_spinner=False)
def _live(folder: str, m1: float, m2: float):
    return D.read_live_notes(Path(folder))


def live_notes():
    r = D.results_dir()
    return _live(str(r), _mtime(r / "live_ollama_v2_all" / "notes.jsonl"), _mtime(r / "live_ollama_v2"))


def need_meta():
    return load("json", D.artifacts_dir() / "need_meta.json")


def outputs():
    return load("parquet", D.artifacts_dir() / "patient_outputs.parquet")


def need_drivers():
    return load("parquet", D.artifacts_dir() / "need_drivers.parquet")


def analytic():
    return load("parquet", D.processed_dir() / "care_lens_analytic.parquet")


def dictionary():
    return load("csv", D.processed_dir() / "data_dictionary.csv")


def cleaning_log():
    return load("json", D.processed_dir() / "cleaning_log.json")


def result_csv(name: str):
    return load("csv", D.results_dir() / name)


def need_threshold():
    """Needs-care decision cut-off (Youden J), read from need_meta.json["decision_threshold"]."""
    t = (need_meta() or {}).get("decision_threshold")
    return float(t) if t is not None else None


@st.cache_data(show_spinner=False)
def _queue(oof_m: float, an_m: float, notes_m: float, meta_m: float, out_m: float, nmeta_m: float):
    o = oof()
    if o is None:
        return None
    m = meta() or {}
    q = D.add_priority(D.build_queue(o, analytic(), notes(), m.get("threshold"), outputs=outputs()))
    if "needs_care_prob" in q:
        t = need_threshold()
        q["needs_care_label"] = [D.need_care_label(p, t) for p in q["needs_care_prob"]]
    return q


def queue():
    a = D.artifacts_dir()
    return _queue(_mtime(a / "oof_predictions.parquet"),
                  _mtime(D.processed_dir() / "care_lens_analytic.parquet"),
                  _mtime(a / "review_notes.jsonl"), _mtime(a / "model_meta.json"),
                  _mtime(a / "patient_outputs.parquet"), _mtime(a / "need_meta.json"))


# ----------------------------------------------------------------------------- small helpers
def missing(what: str, key: str | None = None):
    st.info(f"**{what}** not generated yet - run `{D.PRODUCER.get(key or what, 'python run_all.py')}`.",
            icon=":material/hourglass_empty:")


def pct(x, d=1):
    try:
        return "n/a" if x is None or pd.isna(x) else f"{100 * float(x):.{d}f}%"
    except (TypeError, ValueError):
        return "n/a"


def num(x, d=3):
    try:
        return "n/a" if x is None else f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "n/a"


def ci_text(ci, d=3):
    return f"95% CI {ci[0]:.{d}f} to {ci[1]:.{d}f}" if ci and len(ci) == 2 else ""


def open_patient(pid):
    st.session_state["patient_id"] = int(pid)
    st.session_state["detail_pick"] = int(pid)
    st.session_state["nav"] = "Patient detail"


def scored_frame():
    """Per-person scores + outcomes for both models (patient_outputs), else the gap model alone (OOF)."""
    po = outputs()
    if po is not None and {"care_gap_risk", "care_gap_actual"} <= set(po.columns):
        return po
    o = oof()
    if o is None:
        return None
    return o.rename(columns={"risk": "care_gap_risk", "y": "care_gap_actual"})


@st.cache_data(show_spinner=False)
def roc_curve_points(y: np.ndarray, p: np.ndarray, grid: int = 201):
    from sklearn.metrics import roc_auc_score, roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    xs = np.linspace(0, 1, grid)
    return xs, np.interp(xs, fpr, tpr), float(roc_auc_score(y, p))


@st.cache_data(show_spinner=False)
def decile_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), 10, labels=False) + 1
    return d.groupby("decile").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()


@st.cache_data(show_spinner=False)
def operating_curve(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    rates = tuple(np.round(np.arange(0.02, 0.505, 0.01), 2))
    return D.threshold_table(y, p, rates)


# ----------------------------------------------------------------------------- charts
def roc_chart(curves: list[tuple[str, str, np.ndarray, np.ndarray, float]], key: str):
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=NEUTRAL, width=1),
                    hoverinfo="skip", showlegend=False)
    for name, color, xs, ys, auc in curves:
        fig.add_scatter(x=xs, y=ys, mode="lines", name=f"{name} (AUROC {auc:.3f})", line=dict(color=color, width=2.5),
                        hovertemplate=f"{name}<br>False-positive rate %{{x:.0%}}<br>True-positive rate %{{y:.0%}}<extra></extra>")
    fig.add_annotation(x=0.62, y=0.5, text="random guess", showarrow=False, textangle=-38,
                       font=dict(color=MUTED, size=11))
    fig.update_layout(xaxis=dict(title="False-positive rate", tickformat=".0%", range=[0, 1]),
                      yaxis=dict(title="True-positive rate", tickformat=".0%", range=[0, 1.02]),
                      hovermode="closest")
    ui.chart(fig, key, 330)


def driver_chart(d: pd.DataFrame, xlabel: str = "Contribution to risk (SHAP, log-odds)",
                 raises: str = "raises risk", lowers: str = "lowers risk", key: str = "gap"):
    d = d.copy()
    lab = (d["label"] if "label" in d else d["feature"]).astype(str)
    vt = d["value_text"].astype(str) if "value_text" in d else lab
    d["name"] = [v if len(v) <= 58 else v[:56] + "..." for v in vt]
    d["what"] = lab
    if "direction" not in d or not set(d["direction"]) <= {raises, lowers}:
        d["direction"] = np.where(d["shap"] > 0, raises, lowers)
    d = d.iloc[::-1]
    fig = go.Figure()
    for dirn, color in [(raises, RAISES), (lowers, LOWERS)]:
        s = d[d.direction == dirn]
        if len(s):
            fig.add_bar(x=s["shap"], y=s["name"], orientation="h", name=dirn.capitalize(),
                        marker=dict(color=color, line=dict(width=0), cornerradius=4), customdata=s["what"],
                        hovertemplate="<b>%{customdata}</b><br>%{y}<br>SHAP %{x:+.3f} log-odds<extra>" + dirn + "</extra>")
    fig.add_vline(x=0, line_width=1, line_color=INK_2)
    fig.update_layout(barmode="relative", bargap=0.42, xaxis_title=xlabel,
                      yaxis=dict(categoryorder="array", categoryarray=list(d["name"]), showgrid=False,
                                 tickfont=dict(color=INK, size=12), showline=False),
                      margin=dict(l=8, r=16, t=30, b=8))
    ui.chart(fig, f"drivers_{key}", 70 + 44 * len(d))
    cols = [c for c in ["rank", "label", "signal", "value_text", "direction", "shap"] if c in d]
    with st.expander("Driver table"):
        st.dataframe(d.iloc[::-1][cols].round(3), hide_index=True, width="stretch")


def dot_ci_chart(df: pd.DataFrame, label: str, val: str, lo: str, hi: str, key: str, highlight=None,
                 color=NAVY_2, xtitle="AUROC", ref: float | None = None, ref_label: str = "", height=None):
    """Point + 95% CI whisker per row; `highlight` rows in `color`, the rest neutral."""
    d = df.sort_values(val)
    hl = d[label].map(highlight) if highlight else pd.Series(True, index=d.index)
    fig = go.Figure()
    for flag, c in [(False, NEUTRAL), (True, color)]:
        s = d[hl == flag]
        if not len(s):
            continue
        fig.add_scatter(x=s[val], y=s[label], mode="markers", showlegend=False,
                        marker=dict(color=c, size=11, line=dict(color="#ffffff", width=2)),
                        error_x=dict(type="data", symmetric=False, array=s[hi] - s[val], arrayminus=s[val] - s[lo],
                                     color=c, thickness=1.6, width=0),
                        customdata=np.stack([s[lo], s[hi]], axis=1),
                        hovertemplate="<b>%{y}</b><br>" + xtitle + " %{x:.3f}<br>95% CI %{customdata[0]:.3f} to "
                                      "%{customdata[1]:.3f}<extra></extra>")
    if ref is not None:
        fig.add_vline(x=ref, line_width=1, line_color=MUTED)
        fig.add_annotation(x=ref, y=1.0, yref="paper", text=ref_label, showarrow=False, xanchor="left",
                           yanchor="bottom", font=dict(color=MUTED, size=11))
    fig.update_layout(xaxis_title=xtitle, yaxis=dict(showgrid=False, tickfont=dict(color=INK, size=12),
                                                     categoryorder="array", categoryarray=list(d[label])),
                      margin=dict(l=8, r=16, t=24, b=8))
    ui.chart(fig, key, height or (60 + 34 * len(d)))


# ----------------------------------------------------------------------------- pages
def page_overview():
    log, m, nm, q = cleaning_log() or {}, meta() or {}, need_meta() or {}, queue()
    n = log.get("final_persons") or (len(oof()) if oof() is not None else None)
    hh = log.get("households")
    ui.hero("UMBC capstone · proactive clinical review", "CARE-Lens",
            "From one year of survey data, CARE-Lens predicts who will need care next year and who may be unable "
            "to get it because of cost, then ranks those patients for a care team to review.",
            [c for c in ["MEPS Panels 24 + 25 (2019 to 2021)",
                         f"{n:,} persons · {hh:,} households" if n and hh else None,
                         "Household-grouped 5-fold CV", "Two models · 32 year-1 features"] if c])

    ncv, gcv = nm.get("cv", {}) or {}, m.get("cv", {}) or {}
    tiles = [{"label": "Persons", "value": f"{n:,}" if n else "n/a",
              "sub": f"{hh:,} households" if hh else None}]
    if ncv:
        tiles.append({"label": "Needs care · AUROC", "value": num(ncv.get("auroc")), "accent": NEED,
                      "sub": ci_text(ncv.get("auroc_95ci_cluster_bootstrap"))})
    if gcv:
        tiles.append({"label": "Care gap · AUROC", "value": num(gcv.get("auroc")), "accent": GAP,
                      "sub": ci_text(gcv.get("auroc_95ci_cluster_bootstrap"))})
    if q is not None:
        tiles.append({"label": "On the review list", "value": f"{int(q['flagged'].sum()):,}", "accent": ui.GOLD,
                      "sub": "adults in the top care-gap group"})
    nt = notes()
    if nt:
        ok = sum(1 for v in nt.values() if (v.get("verification") or {}).get("passed") is True)
        tiles.append({"label": "AI notes verified", "value": f"{ok}/{len(nt)}", "accent": ui.GOOD,
                      "sub": "checked against model outputs"})
    ui.kpis(tiles)
    if n is None:
        missing("Dataset", "care_lens_analytic.parquet")

    sf = scored_frame()
    left, right = st.columns([1.15, 1], gap="medium")
    with left, st.container(key="card_roc"):
        ui.card_title("Both models separate cases from non-cases",
                      "ROC curves from out-of-fold predictions: each person scored by a model that never saw their household")
        if sf is None:
            missing("oof_predictions.parquet")
        else:
            curves = []
            if {"needs_care_prob", "needs_care_actual"} <= set(sf.columns):
                xs, ys, auc = roc_curve_points(sf["needs_care_actual"].to_numpy(), sf["needs_care_prob"].to_numpy())
                curves.append(("Needs care in year 2", NEED, xs, ys, auc))
            xs, ys, auc = roc_curve_points(sf["care_gap_actual"].to_numpy(), sf["care_gap_risk"].to_numpy())
            curves.append(("Care-gap risk", GAP, xs, ys, auc))
            roc_chart(curves, "roc_overview")
    with right, st.container(key="card_matrix"):
        ui.card_title("Triage matrix: both scores combined",
                      "Every person lands in one of four priority groups")
        if q is None or "priority" not in q:
            missing("Needs-care outputs", "patient_outputs.parquet")
        else:
            triage_matrix(q)

    left, right = st.columns([1, 1], gap="medium")
    with left, st.container(key="card_deciles"):
        ui.card_title("Care-gap rate climbs steeply with predicted risk",
                      "Observed share reporting a gap in year 2, by decile of care-gap risk")
        if sf is not None:
            decile_chart(sf)
    with right, st.container(key="card_need_cal"):
        ui.card_title("Predicted vs observed, by risk decile",
                      "Calibration of both models: points on the diagonal mean the probabilities can be taken at face value")
        if sf is not None:
            calibration_chart(sf, "cal_overview")

    with st.container(key="card_operating"):
        operating_point(sf, m)

    with st.expander("Model details (both models)"):
        model_detail_tables(nm, m)


def triage_matrix(q: pd.DataFrame):
    counts = q["priority"].value_counts()
    tot = max(int(counts.sum()), 1)

    def cell(name, cls, desc):
        c = int(counts.get(name, 0))
        return (f'<div class="cl-cell {cls}"><div class="t">{ui.esc(name)}</div><div class="n">{c:,}</div>'
                f'<div class="d">{100 * c / tot:.1f}% of persons · {ui.esc(desc)}</div></div>')

    st.markdown(
        '<div class="cl-matrix">'
        '<div></div><div class="axis">Likely needs care</div><div class="axis">Unlikely to need care</div>'
        '<div class="axis">Care-gap flagged</div>'
        + cell("High need + gap risk", "hot", "cost outreach before the visit")
        + cell("Gap risk only", "warm", "access check-in")
        + '<div class="axis">Not flagged</div>'
        + cell("Needs care, low gap risk", "need", "visit readiness")
        + cell("Low priority", "", "standard care")
        + '</div>', unsafe_allow_html=True)
    st.caption("Care-gap flag = adult (18+) in the top care-gap group; the gap score is unreliable for children "
               "(AUROC 0.62), who still get the needs-care score.")


def decile_chart(sf: pd.DataFrame):
    t = decile_table(sf["care_gap_actual"].to_numpy(), sf["care_gap_risk"].to_numpy())
    prev = float(sf["care_gap_actual"].mean())
    colors = [GAP if d == 10 else "rgba(235,104,52,0.45)" for d in t["decile"]]
    fig = go.Figure(go.Bar(x=t["decile"], y=t["observed"], marker=dict(color=colors, line=dict(width=0), cornerradius=4),
                           customdata=t["n"],
                           hovertemplate="Decile %{x}<br>Observed gap rate %{y:.1%}<br>%{customdata:,} persons<extra></extra>"))
    fig.add_hline(y=prev, line_width=1, line_color=INK_2)
    fig.add_annotation(x=1, y=prev, text=f"overall {prev:.1%}", showarrow=False, yanchor="bottom", xanchor="left",
                       font=dict(color=INK_2, size=11))
    top = t.iloc[-1]
    fig.add_annotation(x=10, y=top["observed"], text=f"<b>{top['observed']:.0%}</b>", showarrow=False, yshift=12,
                       font=dict(color=INK, size=13))
    fig.update_layout(xaxis=dict(title="Care-gap risk decile (10 = highest)", tickmode="linear", showgrid=False),
                      yaxis=dict(title="Observed gap rate", tickformat=".0%"), showlegend=False)
    ui.chart(fig, "deciles", 300)
    st.caption(f"The top decile reports a gap {top['observed'] / prev:.1f}x as often as the population average.")


def calibration_chart(sf: pd.DataFrame, key: str):
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=NEUTRAL, width=1), hoverinfo="skip",
                    showlegend=False)
    series = [("Care-gap risk", GAP, "care_gap_actual", "care_gap_risk")]
    if {"needs_care_prob", "needs_care_actual"} <= set(sf.columns):
        series.insert(0, ("Needs care in year 2", NEED, "needs_care_actual", "needs_care_prob"))
    for name, color, y, p in series:
        t = decile_table(sf[y].to_numpy(), sf[p].to_numpy())
        fig.add_scatter(x=t["predicted"], y=t["observed"], mode="lines+markers", name=name,
                        line=dict(color=color, width=2), marker=dict(size=8, color=color, line=dict(color="#fff", width=2)),
                        customdata=t["decile"],
                        hovertemplate=f"{name}<br>Decile %{{customdata}}<br>Predicted %{{x:.1%}}<br>Observed %{{y:.1%}}<extra></extra>")
    fig.update_layout(xaxis=dict(title="Mean predicted probability", tickformat=".0%", range=[0, 1]),
                      yaxis=dict(title="Observed rate", tickformat=".0%", range=[0, 1.02]))
    ui.chart(fig, key, 300)


def operating_point(sf, m: dict):
    ui.card_title("How many patients should the team review?",
                  "Move the slider to trade workload against cases found (care-gap model, all ages)")
    if sf is None:
        missing("oof_predictions.parquet")
        return
    y, p = sf["care_gap_actual"].to_numpy(), sf["care_gap_risk"].to_numpy()
    fr0 = float(m.get("flag_rate", 0.15))
    c = st.columns([1, 1.7], gap="large")
    with c[0]:
        fr = st.slider("Share of patients reviewed", 0.02, 0.50, fr0, 0.01, key="flag_rate", format="%.2f")
        row = D.threshold_table(y, p, (fr,)).iloc[0]
        ui.kpis(cols=2, items=[{"label": "Reviewed", "value": f"{int(row.flagged):,}", "sub": f"top {fr:.0%} by risk"},
                 {"label": "Cases found", "value": pct(row.sensitivity), "accent": GAP, "sub": "sensitivity"},
                 {"label": "Hit rate", "value": pct(row.ppv), "accent": GAP, "sub": "PPV of the list"},
                 {"label": "Lift", "value": f"{row.lift:.1f}x", "sub": "vs. random review"}])
        st.caption(f"Deployed: top {fr0:.0%} (risk >= {num(m.get('threshold'))}), adults only.")
    with c[1]:
        t = operating_curve(y, p)
        fig = go.Figure()
        fig.add_scatter(x=t["flag_rate"], y=t["sensitivity"], mode="lines", name="Cases found (sensitivity)",
                        line=dict(color=GAP, width=2.5), hovertemplate="Review %{x:.0%}: finds %{y:.1%} of cases<extra></extra>")
        fig.add_scatter(x=t["flag_rate"], y=t["ppv"], mode="lines", name="Hit rate (PPV)",
                        line=dict(color=NAVY_2, width=2.5), hovertemplate="Review %{x:.0%}: %{y:.1%} of list are cases<extra></extra>")
        fig.add_vline(x=fr, line_width=1.5, line_color=INK)
        fig.add_scatter(x=[fr, fr], y=[row.sensitivity, row.ppv], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=10, color=[GAP, NAVY_2], line=dict(color="#fff", width=2)))
        fig.update_layout(xaxis=dict(title="Share of patients reviewed", tickformat=".0%"),
                          yaxis=dict(title=None, tickformat=".0%", range=[0, 1]), hovermode="x unified")
        ui.chart(fig, "operating_curve", 300)


def model_detail_tables(nm: dict, m: dict):
    c = st.columns(2)
    for col, md, title, extra in [(c[0], nm, "Primary: needs care in year 2", True),
                                  (c[1], m, "Secondary: care-gap risk", False)]:
        with col:
            st.markdown(f"**{title}**")
            if not md:
                missing("need_meta.json" if extra else "model_meta.json")
                continue
            cv = md.get("cv", {}) or {}
            params = ", ".join(f"{k}={v}" for k, v in (md.get("params") or {}).items()) or "defaults"
            rows = [("Model", f"{md.get('model')} ({params})"),
                    ("AUROC (95% CI)", f"{num(cv.get('auroc'))} ({ci_text(cv.get('auroc_95ci_cluster_bootstrap')).replace('95% CI ', '')})"),
                    ("AUPRC / Brier", f"{num(cv.get('auprc'))} / {num(cv.get('brier'), 4)}"),
                    ("AUROC, survey-weighted", num(cv.get("auroc_weighted")))]
            if extra:
                xp = md.get("cross_panel_auroc") or {}
                rows.append(("Cross-panel AUROC", ", ".join(f"{k}: {num(v)}" for k, v in xp.items()) or "n/a"))
                rows.append(("Decision cut-off", f"{num(md.get('decision_threshold'))} ({md.get('threshold_rule', 'n/a')})"))
                for key, name in [("at_threshold", "At cut-off"), ("at_0.5", "At 0.5")]:
                    a = md.get(key) or {}
                    if a:
                        rows.append((f"{name}: sens / spec / PPV / NPV",
                                     " / ".join(pct(a.get(k)) for k in ["sensitivity", "specificity", "ppv", "npv"])))
            else:
                rows.append(("Review threshold", f"{num(md.get('threshold'))} (top {md.get('flag_rate', 0.15):.0%})"))
            rows += [("Validation", md.get("cv_scheme", "n/a")), ("Features", f"{len(md.get('features', []))} year-1 features"),
                     ("Training rows", f"{md.get('n'):,} ({md.get('positives'):,} positive)"
                      if isinstance(md.get("n"), int) and isinstance(md.get("positives"), int) else "n/a"),
                     ("Trained at", md.get("trained_at", "n/a"))]
            st.dataframe(pd.DataFrame(rows, columns=["Field", "Value"]), hide_index=True, width="stretch")


def page_queue():
    ui.hero("Review queue", "Who should the care team call first?",
            "Patients ranked by care-gap risk, with the needs-care score beside it. Filter the list, click a row, "
            "and open the patient.")
    q = queue()
    if q is None:
        missing("oof_predictions.parquet")
        return
    has_notes = bool(notes())
    has_need = "needs_care_prob" in q
    with st.container(key="card_filters"):
        c = st.columns([1, 1.4, 1.4, 1, 1])
        panels = c[0].multiselect("Panel", sorted(q["PANEL"].unique()), key="f_panel")
        ins = c[1].multiselect("Insurance", sorted(q["insurance"].unique()), key="f_ins")
        ages = c[2].multiselect("Age group", [a for a in D.AGE_LABELS if a in set(q["age_group"])], key="f_age")
        flagged = c[3].toggle("Flagged only", value=True, key="f_flag")
        noted = c[4].toggle("Has agent note", value=False, key="f_note", disabled=not has_notes,
                            help=None if has_notes else "review_notes.jsonl not generated yet")
        prios = [x for x in D.PRIORITY_ORDER if "priority" in q and x in set(q["priority"])]
        prio = st.multiselect("Priority group", prios, key="f_prio", disabled=not has_need,
                              help=None if has_need else "patient_outputs.parquet not generated yet")
    f = q
    if prio and "priority" in f:
        f = f[f["priority"].isin(prio)]
    if panels:
        f = f[f["PANEL"].isin(panels)]
    if ins:
        f = f[f["insurance"].isin(ins)]
    if ages:
        f = f[f["age_group"].isin(ages)]
    if flagged:
        f = f[f["flagged"]]
    if noted and has_notes:
        f = f[f["has_note"]]

    tiles = [{"label": "Patients shown", "value": f"{len(f):,}", "sub": f"of {len(q):,} scored"}]
    if "priority" in f:
        tiles.append({"label": "High need + gap risk", "value": f"{int((f['priority'] == 'High need + gap risk').sum()):,}",
                      "accent": GAP, "sub": "call first"})
    tiles.append({"label": "Median gap risk", "value": pct(f["risk"].median()) if len(f) else "n/a", "accent": GAP,
                  "sub": f"population {pct(q['risk'].median())}"})
    if has_need:
        tiles.append({"label": "Median needs-care", "value": pct(f["needs_care_prob"].median()) if len(f) else "n/a",
                      "accent": NEED, "sub": f"population {pct(q['needs_care_prob'].median())}"})
    if has_notes:
        tiles.append({"label": "With AI note", "value": f"{int(f['has_note'].sum()):,}", "accent": ui.GOOD})
    ui.kpis(tiles)
    if not has_need:
        missing("Needs-care outputs", "patient_outputs.parquet")
    if not has_notes:
        missing("Agent review notes", "review_notes.jsonl")

    if has_need and len(f):
        with st.container(key="card_triage_map"):
            ui.card_title("Triage map", "Each dot is a patient. Right = likely to need care; up = higher risk of a "
                                        "cost-related gap. Orange = on the review list.")
            triage_scatter(f, q)

    with st.container(key="card_table"):
        ui.card_title("Ranked list", "Click a row to select a patient, then open the detail view")
        cols = ["rank", "DUPERSID", "priority", "risk", "needs_care_prob", "needs_care_label", "flagged",
                "age_group", "insurance", "PANEL", "has_note"]
        view = f[[c for c in cols if c in f]].head(500)
        event = st.dataframe(
            view, hide_index=True, width="stretch", height=430, on_select="rerun",
            selection_mode="single-row", key="queue_table",
            column_config={
                "rank": st.column_config.NumberColumn("Rank", width="small"),
                "DUPERSID": st.column_config.NumberColumn("Person ID", format="%d"),
                "priority": st.column_config.TextColumn("Priority group"),
                "risk": st.column_config.ProgressColumn("Care-gap risk", min_value=0.0, max_value=1.0, format="percent"),
                "needs_care_prob": st.column_config.ProgressColumn("Needs care (Y2)", min_value=0.0, max_value=1.0,
                                                                   format="percent"),
                "needs_care_label": "Needs-care call",
                "flagged": st.column_config.CheckboxColumn("On list"),
                "age_group": "Age", "insurance": "Insurance",
                "PANEL": st.column_config.NumberColumn("Panel", width="small"),
                "has_note": st.column_config.CheckboxColumn("AI note"),
            })
        if len(f) > 500:
            st.caption("Showing the 500 highest-risk rows of the filtered queue.")
        sel = getattr(getattr(event, "selection", None), "rows", None) if event is not None else None
        if len(view):
            ids = view["DUPERSID"].tolist()
            if sel and sel != st.session_state.get("_last_sel"):  # only react to a new click
                st.session_state["_last_sel"] = list(sel)
                st.session_state["queue_pick"] = int(view.iloc[sel[0]]["DUPERSID"])
            if st.session_state.get("queue_pick") not in ids:
                st.session_state["queue_pick"] = ids[0]
            c = st.columns([3, 1], vertical_alignment="bottom")
            pid = c[0].selectbox("Selected patient", ids, key="queue_pick",
                                 format_func=lambda i: f"{i}  ·  care-gap risk "
                                                       f"{float(view.loc[view.DUPERSID == i, 'risk'].iloc[0]):.1%}")
            c[1].button("Open patient detail", on_click=open_patient, args=(pid,), type="primary",
                        width="stretch", icon=":material/arrow_forward:")
    st.caption("Both scores are out-of-fold: each person is scored by a model that never saw their household. "
               "Children are never gap-flagged.")


def triage_scatter(f: pd.DataFrame, q: pd.DataFrame):
    d = f.head(6000)
    gap_cut = float((meta() or {}).get("threshold", np.quantile(q["risk"], 0.85)))
    need_cut = need_threshold()
    fig = go.Figure()
    for on, color, name, size, op in [(False, NEUTRAL, "Not on review list", 5, 0.55),
                                      (True, GAP, "On review list (adults, top gap risk)", 6, 0.75)]:
        s = d[d["flagged"] == on]
        if len(s):
            fig.add_scattergl(x=s["needs_care_prob"], y=s["risk"], mode="markers", name=name,
                              marker=dict(color=color, size=size, opacity=op, line=dict(width=0)),
                              customdata=np.stack([s["DUPERSID"], s.get("priority", pd.Series("", index=s.index))], axis=1),
                              hovertemplate="Person %{customdata[0]:.0f}<br>%{customdata[1]}<br>Needs care %{x:.1%}"
                                            "<br>Care-gap risk %{y:.1%}<extra></extra>")
    fig.add_hline(y=gap_cut, line_width=1, line_color=INK_2)
    fig.add_annotation(x=0.0, y=gap_cut, text=f"review threshold {gap_cut:.0%}", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(color=INK_2, size=11))
    if need_cut is not None:
        fig.add_vline(x=need_cut, line_width=1, line_color=INK_2)
        fig.add_annotation(x=need_cut, y=1.0, yref="paper", text=f"needs-care cut-off {need_cut:.0%}",
                           showarrow=False, xanchor="right", yanchor="bottom", font=dict(color=INK_2, size=11))
    ymax = float(min(1.0, max(d["risk"].max() * 1.08, gap_cut * 1.5)))
    fig.update_layout(xaxis=dict(title="Needs-care probability (year 2)", tickformat=".0%", range=[0, 1.01]),
                      yaxis=dict(title="Care-gap risk", tickformat=".0%", range=[0, ymax]),
                      legend=dict(y=1.08), margin=dict(l=8, r=16, t=40, b=8))
    ui.chart(fig, "triage_map", 400)
    if len(f) > len(d):
        st.caption(f"Plotting the {len(d):,} highest-risk of {len(f):,} filtered patients.")


def page_patient():
    q = queue()
    if q is None:
        ui.hero("Patient detail", "Patient detail", "Both scores, the reasons behind them and the AI review note.")
        missing("oof_predictions.parquet")
        return
    ids = q["DUPERSID"].tolist()
    if st.session_state.get("detail_pick") not in ids:
        cur = st.session_state.get("patient_id")
        st.session_state["detail_pick"] = cur if cur in ids else ids[0]
    with st.container(key="card_pick"):
        pid = st.selectbox("Patient (ranked by care-gap risk)", ids, key="detail_pick",
                           format_func=lambda i: f"{i}")
    st.session_state["patient_id"] = int(pid)
    r = q[q.DUPERSID == pid].iloc[0]

    prio = r.get("priority") if "priority" in r and pd.notna(r.get("priority")) else None
    prio_kind = {"High need + gap risk": "crit", "Gap risk only": "gap", "Needs care, low gap risk": "info"}.get(prio, "mute")
    meta_bits = [f"Rank {int(r['rank']):,} of {len(q):,} by care-gap risk"]
    for k, lab in [("age_group", "Age"), ("insurance", "Insurance"), ("PANEL", "Panel")]:
        if k in r and pd.notna(r[k]):
            meta_bits.append(f"{lab} {r[k]}")
    st.markdown(
        f'<div class="cl-phead"><div><div class="id">Patient {int(pid)}</div>'
        f'<div class="meta">{" · ".join(ui.esc(b) for b in meta_bits)}</div></div><div>'
        + (ui.badge(prio, prio_kind) if prio else "")
        + (ui.badge("On review list", "gap") if r.flagged else ui.badge("Not on review list", "mute"))
        + '</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="cl-callout">{ui.esc(DISCLAIMER)}</div>', unsafe_allow_html=True)

    need_col, gap_col = st.columns(2, gap="medium")
    with need_col, st.container(key="card_need_score"):
        prob = r.get("needs_care_prob")
        if prob is None or pd.isna(prob):
            ui.card_title("Primary · needs care in year 2")
            missing("Needs-care outputs", "patient_outputs.parquet")
        else:
            t = need_threshold()
            lab = r.get("needs_care_label")
            call = lab if isinstance(lab, str) else D.need_care_label(prob, t)
            act = r.get("needs_care_actual")
            ui.score_card("Primary · needs care in year 2", prob, t, NEED,
                          f"cut-off {pct(t, 0)}" if t is not None else "",
                          [("Model call", call),
                           ("Actual year 2", "n/a" if act is None or pd.isna(act)
                            else ("Used care" if int(act) == 1 else "No care used"))],
                          ui.badge(call, "info" if call.startswith("Likely") else "mute"))
    with gap_col, st.container(key="card_gap_score"):
        gcut = (meta() or {}).get("threshold")
        gy = r.get("y")
        ui.score_card("Secondary · care-gap risk", r.risk, float(gcut) if gcut is not None else None, GAP,
                      f"review threshold {pct(gcut, 0)}" if gcut is not None else "",
                      [("Risk percentile", f"{r.risk_percentile:.1f}"),
                       ("Actual year 2", "n/a" if gy is None or pd.isna(gy)
                        else ("Reported a gap" if int(gy) == 1 else "No gap reported"))],
                      ui.badge("Flagged for review", "gap") if r.flagged else ui.badge("Not flagged", "mute"))

    left, right = st.columns([1, 1.45], gap="medium")
    with left, st.container(key="card_profile"):
        ui.card_title("Year-1 profile", "What the models saw for this person")
        a = analytic()
        if a is None:
            missing("Patient profile data", "care_lens_analytic.parquet")
        else:
            row = a[a.DUPERSID == pid]
            if row.empty:
                st.info("No profile row for this person.")
            else:
                profile_html(D.patient_profile(row.iloc[0]))
    with right, st.container(key="card_drivers"):
        ui.card_title("Why these scores?", "Top 5 drivers per model (SHAP). Red pushes the score up, blue pulls it down.")
        t1, t2 = st.tabs(["Needs-care score", "Care-gap score"])
        with t1:
            nd = need_drivers()
            if nd is None:
                missing("Needs-care drivers", "need_drivers.parquet")
            else:
                d = nd[nd.DUPERSID == pid].sort_values("rank") if "DUPERSID" in nd else nd.iloc[0:0]
                if d.empty:
                    st.info("No needs-care driver rows for this person.")
                else:
                    driver_chart(d, xlabel="Contribution to needs-care score (log-odds)",
                                 raises="raises need", lowers="lowers need", key="need")
        with t2:
            dr = drivers()
            if dr is None:
                missing("Per-patient drivers (SHAP)", "patient_drivers.parquet")
            else:
                d = dr[dr.DUPERSID == pid].sort_values("rank") if "DUPERSID" in dr else dr.iloc[0:0]
                if d.empty:
                    st.info("No driver rows for this person.")
                else:
                    driver_chart(d)

    with st.container(key="card_note"):
        ui.card_title("AI review note", "Drafted by the review agent, then checked claim by claim against the model outputs")
        nt, ln = notes(), live_notes()
        t_live, t_rule = st.tabs(["Live AI note (llama3.2)", "Rule-based note"])
        with t_live:
            if not ln or pid not in ln:
                st.info("No live AI note for this patient. The live run (local llama3.2 through Ollama) covered the "
                        "review list and part of the 'Needs care, low gap risk' group.")
            else:
                n = ln[pid]
                label, kind = D.live_note_kind(n)
                st.markdown(ui.badge(label, kind) + ui.badge(n.get("live_run", ""), "mute"), unsafe_allow_html=True)
                st.caption("Written on this laptop by a small local AI model, then checked by rules. The AI wrote only "
                           "the three summary sentences; the scores, reasons, actions, urgency and caveats come from "
                           "the models and code. Not reviewed by a clinician.")
                render_note(n)
        with t_rule:
            if nt is None:
                missing("Agent review notes", "review_notes.jsonl")
            elif pid not in nt:
                st.info("No review note was generated for this patient (notes are drafted for the review list only).")
            else:
                render_note(nt[pid])


def profile_html(rows: list[tuple[str, str, str]]):
    groups: dict[str, list[tuple[str, str]]] = {}
    for sig, fact, val in rows:
        groups.setdefault(sig, []).append((fact, val))
    out = "".join(f"<h5>{ui.esc(sig)}</h5>" + "".join(
        f'<div class="row"><span>{ui.esc(f)}</span><span>{ui.esc(v)}</span></div>' for f, v in items)
        for sig, items in groups.items())
    st.markdown(f'<div class="cl-prof">{out}</div>', unsafe_allow_html=True)


def render_note(n: dict):
    ver = n.get("verification") or {}
    passed = ver.get("passed")
    urg = str(n.get("urgency", "n/a"))
    urg_kind = {"high": "crit", "medium": "warn", "low": "good"}.get(urg.lower(), "mute")
    vb = (ui.badge("Verification passed", "good") if passed is True else
          ui.badge("Verification FAILED", "crit") if passed is False else ui.badge("Not verified", "mute"))
    score = ver.get("score")
    head = (ui.badge(f"Urgency: {urg}", urg_kind) + vb
            + (ui.badge(f"score {score}", "mute") if score is not None else "")
            + (ui.badge(n["priority_group"], "info") if n.get("priority_group") else ""))
    acts = n.get("actions") or []
    act_html = "".join(
        f'<div class="cl-act"><div class="num">{i}</div><div><div class="a">{ui.esc(a.get("action", ""))}</div>'
        f'<div class="w">{ui.esc(a.get("rationale", ""))}'
        + (f' <i>(driver: {ui.esc(a["driver"])})</i>' if a.get("driver") else "") + '</div></div></div>'
        for i, a in enumerate(acts, 1))
    st.markdown(f'<div class="cl-note">{head}<div class="sum">{ui.esc(n.get("summary", "(no summary)"))}</div>'
                + (f'<div class="cl-card-sub" style="margin-top:6px"><b>Suggested actions</b></div>{act_html}' if acts else "")
                + '</div>', unsafe_allow_html=True)
    if n.get("caveats"):
        with st.expander("Caveats"):
            for cv in n["caveats"]:
                st.markdown(f"- {cv}")
    if ver.get("issues"):
        with st.expander(f"Verification issues ({len(ver['issues'])})", expanded=passed is False):
            for i in ver["issues"]:
                st.markdown(f"- {i}")
    st.caption(f"Generated by {n.get('generated_by', 'unknown')} at {n.get('generated_at', 'n/a')}. "
               "AI-drafted; a clinician must review before any action.")


def show_csv(p: Path):
    df = load("csv", p)
    st.markdown(f"**{p.stem.replace('_', ' ')}**  `{p.name}`")
    if df is None:
        st.info("Could not read file.")
        return
    numc = df.select_dtypes("number").columns
    st.dataframe(df.round(4) if len(numc) else df, hide_index=True, width="stretch")


def page_evidence():
    ui.hero("Model & evidence", "Does it hold up?",
            "Model comparison, calibration, what each signal adds, and whether the model works equally well "
            "across groups. Every chart is read from the saved results files.")
    nm, m = need_meta() or {}, meta() or {}

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card_compare"):
        ui.card_title("Simple beats complex: no finalist is significantly better",
                      "Care-gap AUROC with 95% CI, nested household-grouped CV; logistic regression was chosen")
        mc = result_csv("model_comparison.csv")
        if mc is not None and {"label", "pooled_oof_auroc", "pooled_auroc_ci_lo", "pooled_auroc_ci_hi"} <= set(mc.columns):
            dot_ci_chart(mc, "label", "pooled_oof_auroc", "pooled_auroc_ci_lo", "pooled_auroc_ci_hi", "cmp",
                         highlight=lambda s: "ogistic" in str(s), color=GAP, height=260)
        else:
            missing("model_comparison.csv", "results")
    with right, st.container(key="card_zoo"):
        mz = result_csv("model_zoo.csv")
        n_zoo = len(mz) if mz is not None else 0
        ui.card_title(f"{n_zoo} model configurations tested" if n_zoo else "Model search",
                      "Care-gap AUROC per configuration, best first; most sit within 0.01 of the best")
        if mz is not None and {"model", "family", "auroc"} <= set(mz.columns):
            zoo_chart(mz)
        else:
            missing("model_zoo.csv", "results")

    with st.container(key="card_cal_ev"):
        ui.card_title("Calibration: predicted probabilities match observed rates",
                      "Out-of-fold, by risk decile, for both models")
        sf = scored_frame()
        if sf is not None:
            calibration_chart(sf, "cal_evidence")

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card_ablation"):
        ui.card_title("A past cost-related gap is the strongest warning sign",
                      "Care-gap AUROC (95% CI) when the model sees only some signal groups; logistic regression")
        ab = result_csv("ablation_table.csv")
        if ab is not None and {"model", "config", "auroc_pooled_oof", "auroc_ci_lo", "auroc_ci_hi"} <= set(ab.columns):
            keep = ["all (MAIN_FEATURES)", "patient_reported only", "context only", "medication only",
                    "appointments only", "all minus prior-gap items", "all minus patient_reported",
                    "all minus medication", "all minus appointments"]
            d = ab[(ab.model == "lr") & ab.config.isin(keep)].copy()
            d["config"] = d["config"].str.replace("all (MAIN_FEATURES)", "All signals", regex=False) \
                .str.replace("_", "-", regex=False)
            dot_ci_chart(d, "config", "auroc_pooled_oof", "auroc_ci_lo", "auroc_ci_hi", "ablation",
                         highlight=lambda s: s == "All signals", color=GAP, height=330)
        else:
            missing("ablation_table.csv", "results")
    with right, st.container(key="card_age"):
        ui.card_title("Children: the gap score is unreliable, so the review list is adults only",
                      "AUROC (95% CI) by age group for both models")
        ag = result_csv("age_scope.csv")
        if ag is not None and {"section", "model", "group", "auroc", "auroc_lo", "auroc_hi"} <= set(ag.columns):
            age_chart(ag[ag.section == "subgroup"])
        else:
            missing("age_scope.csv", "results")

    with st.container(key="card_fair"):
        ui.card_title("Fairness: discrimination is similar across groups",
                      "Care-gap AUROC (95% CI) by subgroup; the vertical line is the overall AUROC")
        ft = result_csv("fairness_table.csv")
        if ft is not None and {"attribute", "group", "auroc", "auroc_lo", "auroc_hi"} <= set(ft.columns):
            fairness_chart(ft)
        else:
            missing("fairness_table.csv", "results")

    ui.section("All result files", "Every table, note and figure behind the charts above")
    found = D.list_results()
    groups = D.group_results(found)
    if not groups:
        missing("Evaluation results in reports/results/", "results")
        return
    tabs = st.tabs(list(groups))
    for tab, (section, files) in zip(tabs, groups.items()):
        with tab:
            for p in files["csv"]:
                show_csv(p)
            for p in files["md"]:
                with st.expander(f"Notes: {p.name}", expanded=not files["csv"]):
                    st.markdown(p.read_text(encoding="utf-8", errors="replace"))
            for p in files["png"]:
                st.image(str(p), caption=p.name)
    pending = [s for s, _ in D.RESULT_SECTIONS if s not in groups]
    if pending:
        st.caption("Not generated yet: " + ", ".join(pending) + ".")


def zoo_chart(mz: pd.DataFrame):
    ref = mz[mz["family"] == "Reference"]
    d = mz[mz["family"] != "Reference"].dropna(subset=["auroc"]).sort_values("auroc", ascending=False).reset_index(drop=True)
    d["pos"] = np.arange(1, len(d) + 1)
    is_lr = d["model"].str.contains("Logistic", case=False)
    best = float(d["auroc"].max())
    fig = go.Figure()
    fig.add_hrect(y0=best - 0.01, y1=best, fillcolor="rgba(235,104,52,0.08)", line_width=0)
    for flag, color, name in [(False, NEUTRAL, "Other configurations"), (True, GAP, "Logistic regression")]:
        s = d[is_lr == flag]
        fig.add_scatter(x=s["pos"], y=s["auroc"], mode="markers", name=name,
                        marker=dict(color=color, size=9 if flag else 7, line=dict(color="#fff", width=1.5)),
                        customdata=np.stack([s["model"], s["family"]], axis=1),
                        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>AUROC %{y:.3f}<extra></extra>")
    fig.add_annotation(x=len(d), y=best - 0.005, text="within 0.01 of the best", showarrow=False, xanchor="right",
                       font=dict(color=INK_2, size=11))
    fig.update_layout(xaxis=dict(title="Rank", showgrid=False),
                      yaxis=dict(title="AUROC", tickformat=".2f", range=[float(d["auroc"].min()) - 0.01, best + 0.008]))
    ui.chart(fig, "zoo", 260)
    if len(ref):
        st.caption(f"Not shown: the dummy baseline ({', '.join(ref['model'])}), AUROC {float(ref['auroc'].iloc[0]):.2f}.")


def age_chart(ag: pd.DataFrame):
    order = ["children <18", "adults 18-64", "adults 65+", "adults 18+", "all ages"]
    fig = go.Figure()
    for model_key, color, name, dy in [("needs_care", NEED, "Needs care in year 2", -0.12),
                                       ("care_gap", GAP, "Care-gap risk", 0.12)]:
        s = ag[ag.model.str.startswith(model_key)].copy()
        s = s[s.group.isin(order)]
        s["y"] = s.group.map({g: i for i, g in enumerate(order)}) + dy
        fig.add_scatter(x=s["auroc"], y=s["y"], mode="markers", name=name,
                        marker=dict(color=color, size=11, line=dict(color="#fff", width=2)),
                        error_x=dict(type="data", symmetric=False, array=s["auroc_hi"] - s["auroc"],
                                     arrayminus=s["auroc"] - s["auroc_lo"], color=color, thickness=1.6, width=0),
                        customdata=np.stack([s["group"], s["auroc_lo"], s["auroc_hi"], s["n"]], axis=1),
                        hovertemplate=f"<b>{name}</b><br>%{{customdata[0]}} (n=%{{customdata[3]:,.0f}})<br>AUROC %{{x:.3f}}"
                                      "<br>95% CI %{customdata[1]:.3f} to %{customdata[2]:.3f}<extra></extra>")
    fig.update_layout(yaxis=dict(tickmode="array", tickvals=list(range(len(order))), ticktext=order, autorange="reversed",
                                 showgrid=False, tickfont=dict(color=INK, size=12)),
                      xaxis=dict(title="AUROC"), margin=dict(l=8, r=16, t=30, b=8))
    ui.chart(fig, "age_scope", 330)


def fairness_chart(ft: pd.DataFrame):
    d = ft[ft.attribute != "Overall"].copy()
    overall = ft.loc[ft.attribute == "Overall", "auroc"]
    d["label"] = d["attribute"] + " · " + d["group"].astype(str)
    d = d.iloc[::-1]
    fig = go.Figure()
    fig.add_scatter(x=d["auroc"], y=d["label"], mode="markers", showlegend=False,
                    marker=dict(color=GAP, size=10, line=dict(color="#fff", width=2)),
                    error_x=dict(type="data", symmetric=False, array=d["auroc_hi"] - d["auroc"],
                                 arrayminus=d["auroc"] - d["auroc_lo"], color=GAP, thickness=1.5, width=0),
                    customdata=np.stack([d["n"], d["prevalence"], d["auroc_lo"], d["auroc_hi"]], axis=1),
                    hovertemplate="<b>%{y}</b><br>n=%{customdata[0]:,.0f} · gap rate %{customdata[1]:.1%}"
                                  "<br>AUROC %{x:.3f} (95% CI %{customdata[2]:.3f} to %{customdata[3]:.3f})<extra></extra>")
    if len(overall):
        fig.add_vline(x=float(overall.iloc[0]), line_width=1, line_color=INK_2)
        fig.add_annotation(x=float(overall.iloc[0]), y=1.0, yref="paper", text=f"overall {float(overall.iloc[0]):.3f}",
                           showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=INK_2, size=11))
    fig.update_layout(xaxis=dict(title="AUROC"), yaxis=dict(showgrid=False, tickfont=dict(color=INK, size=11.5)),
                      margin=dict(l=8, r=16, t=26, b=8))
    ui.chart(fig, "fairness", 60 + 26 * len(d))


def page_data():
    ui.hero("Data & pipeline", "From raw MEPS files to two risk scores",
            "MEPS longitudinal Panels 24 (2019 to 2020) and 25 (2020 to 2021): year-1 answers are the features, "
            "year-2 answers are the outcomes. Public, de-identified files.")
    log = cleaning_log()
    if not log:
        missing("cleaning_log.json")
    else:
        ui.kpis([{"label": "Final persons", "value": f"{log.get('final_persons', 0):,}"},
                 {"label": "Households", "value": f"{log.get('households', 0):,}", "sub": "the cross-validation unit"},
                 {"label": "Used care in year 2", "value": pct(log.get("uses_care_rate")), "accent": NEED,
                  "sub": f"{log.get('uses_care_y2', 0):,} persons"},
                 {"label": "Care gap in year 2", "value": pct(log.get("prevalence")), "accent": GAP,
                  "sub": f"{log.get('positives', 0):,} persons"},
                 {"label": "Candidate features", "value": str(log.get("n_features", "n/a")), "sub": "32 used in the models"}])
        lg = pd.DataFrame(log.get("log", []))
        if len(lg):
            left, right = st.columns([1.3, 1], gap="medium")
            with left, st.container(key="card_funnel"):
                ui.card_title("Cleaning funnel", "Persons kept at each step, by panel")
                funnel_chart(lg)
            with right, st.container(key="card_pipeline"):
                ui.card_title("Pipeline", "One command rebuilds everything: python run_all.py")
                steps = [("1", "Convert raw MEPS files"), ("2", "Build the analytic dataset"),
                         ("3", "Train both models (grouped CV)"), ("4", "Explain: SHAP drivers per patient"),
                         ("5", "Ablation, fairness, age scope"), ("6", "Freeze headline numbers"),
                         ("7", "AI review notes + verification")]
                st.markdown("".join(f'<div class="cl-act"><div class="num">{i}</div><div><div class="a">{ui.esc(t)}</div>'
                                    "</div></div>" for i, t in steps), unsafe_allow_html=True)

    dd = dictionary()
    with st.container(key="card_dict"):
        ui.card_title("Data dictionary", "Every candidate feature, its signal group and whether the model uses it")
        if dd is None:
            missing("data_dictionary.csv")
        else:
            m = meta() or {}
            used = set(m.get("features", []))
            dd = dd.copy()
            if used:
                dd.insert(1, "in_model", dd["variable"].isin(used))
            if "signal" in dd:
                dd["signal"] = dd["signal"].map(lambda s: D.SIGNAL_LABELS.get(s, s))
                sig = st.multiselect("Signal group", sorted(dd["signal"].unique()), key="dd_signal")
                if sig:
                    dd = dd[dd["signal"].isin(sig)]
            st.dataframe(dd, hide_index=True, width="stretch",
                         column_config={"in_model": st.column_config.CheckboxColumn("In model")})
            st.caption("Communication items were fielded only in Panel 24 year 1, so they are tested in a separate "
                       "Panel 24 side model rather than the main model.")
    eda = D.ROOT / "reports" / "progress" / "eda"
    figs = sorted(eda.glob("*.png")) if eda.exists() else []
    if figs:
        with st.expander("Exploratory figures"):
            cols = st.columns(2)
            for i, p in enumerate(figs):
                cols[i % 2].image(str(p), caption=p.name)


def funnel_chart(lg: pd.DataFrame):
    wide = lg.pivot(index="step", columns="panel", values="persons").sort_index()
    steps = list(wide.index)
    fig = go.Figure()
    for panel, color in zip(wide.columns, [NAVY_2, "#86b6ef"]):
        fig.add_bar(y=steps, x=wide[panel], orientation="h", name=f"Panel {panel}",
                    marker=dict(color=color, line=dict(color="#ffffff", width=2)),
                    hovertemplate=f"Panel {panel}<br>%{{y}}<br>%{{x:,}} persons<extra></extra>")
    totals = wide.sum(axis=1)
    fig.add_scatter(y=steps, x=totals, mode="text", text=[f"{t:,}" for t in totals], textposition="middle right",
                    showlegend=False, hoverinfo="skip", textfont=dict(color=INK, size=12))
    fig.update_layout(barmode="stack", bargap=0.45, legend=dict(traceorder="normal"),
                      xaxis=dict(title="Persons", range=[0, float(totals.max()) * 1.15]),
                      yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=12)),
                      margin=dict(l=8, r=16, t=30, b=8))
    ui.chart(fig, "funnel", 280)


# ----------------------------------------------------------------------------- live AI (version 2) page
def page_live():
    ui.hero("Live AI notes", "Version 2: the AI writes, our code checks",
            "A free llama3.2 model ran on this laptop (Ollama). Our code gathered each patient's facts; the AI wrote "
            "only a 3-sentence summary; a rule checker tested every sentence (up to 3 tries). If the AI still failed, "
            "the rule-based note was used and labelled. Read from saved results: the AI does not run here.",
            chips=["llama3.2 via Ollama", "patient data stays on the laptop", "not reviewed by a clinician"])
    runs = load("live_runs", D.results_dir())
    tests = load("live_tests", D.results_dir())
    if runs is None:
        st.info("No live AI run found. Run `python src/live_agent_v2_all.py` (needs Ollama with llama3.2) to create "
                "reports/results/live_ollama_v2_all/notes.jsonl.")
        return

    rl = runs[runs.on_review_list]
    ex = runs[~runs.on_review_list]
    ok_rl = int((rl.status == "AI note passed").sum())
    ok_ex = int((ex.status == "AI note passed").sum())
    tiles = [{"label": "Review-list notes", "value": f"{len(rl):,}", "sub": "flagged adults"},
             {"label": "AI note passed", "value": f"{ok_rl:,}", "accent": ui.GOOD,
              "sub": f"{ok_rl / max(len(rl), 1):.1%} of the review list"},
             {"label": "Rule-based backup", "value": f"{int((rl.status == 'Rule-based backup').sum()):,}",
              "accent": GAP, "sub": "AI text rejected, labelled"}]
    if len(ex):
        tiles.append({"label": "Extra group", "value": f"{ok_ex:,} / {len(ex):,}", "accent": NEED,
                      "sub": f"{ok_ex / len(ex):.1%} passed (not flagged)"})
    if tests is not None:
        tiles.append({"label": "10-patient test", "value": f"{int(tests.passed.sum())} / {len(tests)}",
                      "accent": NAVY_2, "sub": "passed the checker"})
    ui.kpis(tiles)

    with st.container(key="card_live_groups"):
        ui.card_title("Results by priority group", "How many notes the AI wrote that passed every check")
        g = (runs.assign(ai=runs.status.eq("AI note passed"), backup=runs.status.eq("Rule-based backup"))
             .groupby("group", sort=False)
             .agg(notes=("patient_id", "size"), ai_passed=("ai", "sum"), backup=("backup", "sum"),
                  median_seconds=("seconds", "median"), on_list=("on_review_list", "first"))
             .reset_index())
        g["pass_rate"] = g.ai_passed / g.notes
        st.dataframe(g[["group", "on_list", "notes", "ai_passed", "backup", "pass_rate", "median_seconds"]],
                     hide_index=True, width="stretch", column_config={
                         "group": "Priority group", "on_list": st.column_config.CheckboxColumn("On review list"),
                         "notes": "Notes", "ai_passed": "AI note passed", "backup": "Rule-based backup",
                         "pass_rate": st.column_config.ProgressColumn("Pass rate", min_value=0.0, max_value=1.0,
                                                                      format="percent"),
                         "median_seconds": st.column_config.NumberColumn("Median seconds", format="%.0f")})
        st.caption("How to read: each row is one priority group. 'AI note passed' means the AI's summary passed every "
                   "rule; 'Rule-based backup' means the AI failed 3 times, so the code-written note was used instead.")

    with st.container(key="card_live_browse"):
        ui.card_title("Browse the AI notes", "Filter, click a row, and read the full note")
        c = st.columns(3)
        groups = ["All"] + list(dict.fromkeys(runs.group))
        gsel = c[0].selectbox("Priority group", groups, key="live_group")
        ssel = c[1].selectbox("Status", ["All"] + sorted(runs.status.unique()), key="live_status")
        txt = c[2].text_input("Search the summary text", key="live_search")
        f = runs
        if gsel != "All":
            f = f[f.group == gsel]
        if ssel != "All":
            f = f[f.status == ssel]
        if txt:
            f = f[f.summary.str.contains(txt, case=False, regex=False)]
        view = f[["patient_id", "group", "status", "attempts", "seconds", "summary"]].head(500)
        event = st.dataframe(view, hide_index=True, width="stretch", height=360, on_select="rerun",
                             selection_mode="single-row", key="live_table", column_config={
                                 "patient_id": st.column_config.NumberColumn("Person ID", format="%d"),
                                 "group": "Priority group", "status": "Status",
                                 "attempts": st.column_config.NumberColumn("Tries", width="small"),
                                 "seconds": st.column_config.NumberColumn("Seconds", format="%.0f", width="small"),
                                 "summary": st.column_config.TextColumn("AI summary", width="large")})
        st.caption(f"{len(f):,} notes match" + (" (showing the first 500)." if len(f) > 500 else "."))
        if len(view):
            sel = getattr(getattr(event, "selection", None), "rows", None) if event is not None else None
            pid = int(view.iloc[sel[0]]["patient_id"]) if sel else int(view.iloc[0]["patient_id"])
            ln = live_notes() or {}
            cc = st.columns([3, 1], vertical_alignment="bottom")
            cc[0].markdown(f"**Full note for patient {pid}**" + ("" if sel else " (first row; click a row to change)"))
            cc[1].button("Open patient detail", key="live_open", on_click=open_patient, args=(pid,),
                         type="primary", width="stretch", icon=":material/arrow_forward:")
            if pid in ln:
                label, kind = D.live_note_kind(ln[pid])
                st.markdown(ui.badge(label, kind), unsafe_allow_html=True)
                render_note(ln[pid])

    if tests is not None:
        with st.container(key="card_live_test"):
            ui.card_title("Version 2 test run (10 patients)",
                          "Pass rule written down before the test; 9 of 10 passed. Patient 2461213101 was blocked.")
            st.dataframe(tests, hide_index=True, width="stretch", column_config={
                "rank": st.column_config.NumberColumn("Rank", width="small"),
                "patient_id": st.column_config.NumberColumn("Person ID", format="%d"),
                "attempts": "Tries", "seconds": st.column_config.NumberColumn("Seconds", format="%.0f"),
                "passed": st.column_config.CheckboxColumn("Passed"), "issues": "Checker issues"})

    audit = D.results_dir() / "live_ollama_v2_all" / "AUDIT_RESULT.md"
    if audit.exists():
        with st.expander("Audit of 40 random review-list notes (two separate AI auditors)"):
            st.markdown(audit.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- router
with st.sidebar:
    st.markdown('<div class="cl-brand"><div class="logo">CL</div><div class="name">CARE-Lens</div></div>'
                '<div class="cl-side-sub">Needs-care and care-gap review</div>', unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="cl-side-label">Models</div>', unsafe_allow_html=True)
    ui.side_status({
        "Needs-care model": (D.artifacts_dir() / "need_meta.json").exists(),
        "Needs-care outputs": (D.artifacts_dir() / "patient_outputs.parquet").exists(),
        "Needs-care drivers": (D.artifacts_dir() / "need_drivers.parquet").exists(),
        "Gap-risk model": (D.artifacts_dir() / "model_meta.json").exists(),
        "OOF risk": (D.artifacts_dir() / "oof_predictions.parquet").exists(),
        "SHAP drivers": (D.artifacts_dir() / "patient_drivers.parquet").exists(),
        "Review notes": (D.artifacts_dir() / "review_notes.jsonl").exists(),
        "Results tables": any(D.list_results().values()),
    })
    st.divider()
    st.markdown(f'<div class="cl-side-note">{ui.esc(DISCLAIMER)}</div>', unsafe_allow_html=True)

def _go(name: str):
    st.session_state["nav"] = name


# page buttons at the top, so every page can be reached even when the sidebar is closed
for _c, _name in zip(st.columns(len(PAGES)), PAGES):
    _c.button(_name, key=f"top_{_name}", on_click=_go, args=(_name,), width="stretch",
              type="primary" if _name == page else "secondary")

{"Overview": page_overview, "Review queue": page_queue, "Patient detail": page_patient,
 "Live AI notes": page_live, "Model & evidence": page_evidence, "Data": page_data}[page]()
