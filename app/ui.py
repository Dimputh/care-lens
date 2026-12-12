"""CARE-Lens dashboard design system: tokens, global CSS, a Plotly template and small HTML components.

Kept separate from the pages so every chart and tile shares one look. Colours follow the validated
data-viz palette: blue = needs-care (primary) model, orange = care-gap (secondary) model, red/blue =
a driver that raises/lowers a score. Status colours are reserved for state (flagged, verified, failed).
"""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ----------------------------------------------------------------------------- tokens
NAVY = "#0f1b2d"
NAVY_2 = "#1f3a5f"
GOLD = "#E5A823"
GOLD_DARK = "#B8860B"
PAGE = "#f4f6f9"
CARD = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#eceae4"
AXIS = "#c3c2b7"
NEUTRAL = "#c3c2b7"      # de-emphasized marks

NEED = "#2a78d6"         # primary model: needs care in year 2
GAP = "#eb6834"          # secondary model: care-gap risk
RAISES = "#e34948"       # driver pushes the score up
LOWERS = "#2a78d6"       # driver pushes the score down
GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
GOOD_TEXT = "#006300"

FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

# ----------------------------------------------------------------------------- plotly template
pio.templates["carelens"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, size=12.5, color=INK_2),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[NEED, GAP, "#1baf7a", "#6250d6"],
    margin=dict(l=8, r=16, t=8, b=8),
    xaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", tickfont=dict(color=MUTED),
               title=dict(font=dict(color=INK_2, size=12)), showline=True),
    yaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", tickfont=dict(color=MUTED),
               title=dict(font=dict(color=INK_2, size=12))),
    legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom",
                font=dict(color=INK_2, size=12), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor="#d9d7cf", font=dict(family=FONT, color=INK, size=12.5)),
    bargap=0.38,
))
pio.templates.default = "carelens"


def chart(fig: go.Figure, key: str, height: int = 320):
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=key)


# ----------------------------------------------------------------------------- global CSS
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{ font-family: {FONT}; }}
.stApp {{ background: {PAGE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {{ visibility: hidden; height: 0; }}
/* keep the open/close-sidebar buttons visible although the toolbar is hidden */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"],
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] * {{ visibility: visible !important; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {{
  background: #ffffff; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.25); }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1360px; }}
h1, h2, h3, h4 {{ font-family: {FONT}; letter-spacing: -0.01em; color: {INK}; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #dfe5ee; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding: 9px 12px; border-radius: 10px; width: 100%; transition: background .15s; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,0.06); }}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] {{
  background: rgba(229,168,35,0.16); box-shadow: inset 3px 0 0 {GOLD}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] p {{ color: #fff; font-weight: 600; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{ display: none !important; }}
section[data-testid="stSidebar"] [role="radiogroup"] p {{ font-size: 0.95rem; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.10); }}
.cl-brand {{ display:flex; align-items:center; gap:10px; margin: 4px 0 2px 0; }}
.cl-brand .logo {{ width:34px; height:34px; border-radius:9px; background:{GOLD}; color:{NAVY} !important;
  display:flex; align-items:center; justify-content:center; font-weight:800; font-size:1.05rem; }}
.cl-brand .name {{ font-size:1.25rem; font-weight:800; color:#fff !important; letter-spacing:-0.01em; }}
.cl-side-sub {{ font-size:.8rem; color:#9fb0c6 !important; margin: 0 0 14px 2px; }}
.cl-side-label {{ font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; color:#7f91a9 !important;
  margin: 6px 0 6px 2px; font-weight:600; }}
.cl-status {{ display:flex; align-items:center; gap:8px; font-size:.82rem; margin: 3px 0 3px 2px; color:#c9d3e0 !important; }}
.cl-status .dot {{ width:7px; height:7px; border-radius:50%; flex:none; }}
.cl-side-note {{ font-size:.75rem; color:#8a9bb2 !important; line-height:1.45; }}

/* hero */
.cl-hero {{ position:relative; overflow:hidden; border-radius:18px; padding:26px 30px 24px 30px; margin-bottom:22px;
  background: radial-gradient(1200px 300px at 85% -40%, rgba(229,168,35,0.28), transparent 60%),
              linear-gradient(120deg, {NAVY} 0%, {NAVY_2} 100%); color:#fff; }}
.cl-hero .eyebrow {{ font-size:.74rem; letter-spacing:.12em; text-transform:uppercase; color:{GOLD}; font-weight:700; }}
.cl-hero h1 {{ color:#fff; font-size:1.95rem; font-weight:800; margin:6px 0 6px 0; padding:0; line-height:1.15; }}
.cl-hero p {{ color:#c9d3e0; margin:0; font-size:.98rem; max-width: 920px; }}
.cl-chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }}
.cl-chip {{ font-size:.78rem; padding:5px 11px; border-radius:999px; background:rgba(255,255,255,0.08);
  border:1px solid rgba(255,255,255,0.14); color:#e6ecf4; }}

/* section titles */
.cl-sec {{ margin: 26px 0 10px 0; }}
.cl-sec h3 {{ font-size:1.18rem; font-weight:700; margin:0; padding:0; }}
.cl-sec p {{ font-size:.88rem; color:{INK_2}; margin:3px 0 0 0; }}

/* cards: keyed containers whose key starts with "card" */
div[class*="st-key-card"] {{ background:{CARD}; border:1px solid rgba(15,27,45,0.08); border-radius:16px;
  padding:18px 20px 14px 20px; box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 6px 18px rgba(16,24,40,.04); }}
.cl-card-title {{ font-size:.98rem; font-weight:700; color:{INK}; margin:0 0 2px 0; }}
.cl-card-sub {{ font-size:.82rem; color:{INK_2}; margin:0 0 8px 0; }}

/* KPI tiles */
.cl-kpis {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:14px; margin: 4px 0 6px 0; }}
.cl-kpi {{ background:{CARD}; border:1px solid rgba(15,27,45,0.08); border-radius:16px; padding:16px 18px 14px 18px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 6px 18px rgba(16,24,40,.04); position:relative; overflow:hidden; }}
.cl-kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background: var(--accent, {NAVY_2}); }}
.cl-kpi .lab {{ font-size:.78rem; color:{INK_2}; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }}
.cl-kpi .val {{ font-size:1.9rem; font-weight:800; color:{INK}; line-height:1.15; margin-top:6px; letter-spacing:-0.02em; }}
.cl-kpi .sub {{ font-size:.8rem; color:{MUTED}; margin-top:3px; }}

/* triage matrix */
.cl-matrix {{ display:grid; grid-template-columns: 92px 1fr 1fr; grid-template-rows: auto 1fr 1fr; gap:10px; }}
.cl-matrix .axis {{ font-size:.74rem; color:{INK_2}; font-weight:600; text-transform:uppercase; letter-spacing:.05em;
  display:flex; align-items:center; justify-content:center; text-align:center; }}
.cl-cell {{ border-radius:14px; padding:14px 16px; border:1px solid rgba(15,27,45,0.08); background:#fbfbfa; }}
.cl-cell .n {{ font-size:1.7rem; font-weight:800; color:{INK}; letter-spacing:-0.02em; }}
.cl-cell .t {{ font-size:.86rem; font-weight:700; color:{INK}; }}
.cl-cell .d {{ font-size:.78rem; color:{INK_2}; margin-top:2px; }}
.cl-cell.hot {{ background: rgba(235,104,52,0.10); border-color: rgba(235,104,52,0.55); }}
.cl-cell.warm {{ background: rgba(235,104,52,0.04); border-color: rgba(235,104,52,0.30); }}
.cl-cell.need {{ background: rgba(42,120,214,0.06); border-color: rgba(42,120,214,0.28); }}

/* badges */
.cl-badge {{ display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-weight:600;
  font-size:.78rem; margin:0 6px 4px 0; border:1px solid transparent; }}
.cl-badge.crit {{ background:#fdecec; color:#a32020; border-color:#f5c2c2; }}
.cl-badge.warn {{ background:#fff6e0; color:#7a5200; border-color:#f6dc9c; }}
.cl-badge.good {{ background:#e9f6e9; color:{GOOD_TEXT}; border-color:#bfe3bf; }}
.cl-badge.info {{ background:#eaf2fc; color:#1c5cab; border-color:#c7dcf6; }}
.cl-badge.gap {{ background:#fdeee7; color:#a3401a; border-color:#f6cdb9; }}
.cl-badge.mute {{ background:#f1f0ec; color:{INK_2}; border-color:#e1e0d9; }}

/* score card (bullet bar) */
.cl-score .top {{ display:flex; align-items:baseline; justify-content:space-between; gap:10px; }}
.cl-score .big {{ font-size:2.3rem; font-weight:800; letter-spacing:-0.03em; color:{INK}; line-height:1.05; }}
.cl-score .lab {{ font-size:.8rem; color:{INK_2}; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }}
.cl-track {{ position:relative; height:12px; border-radius:999px; background:#eeede8; margin:14px 0 6px 0; }}
.cl-fill {{ position:absolute; left:0; top:0; bottom:0; border-radius:999px; }}
.cl-cut {{ position:absolute; top:-5px; width:2px; height:22px; background:{INK}; border-radius:2px; }}
.cl-scale {{ position:relative; height:16px; font-size:.72rem; color:{MUTED}; }}
.cl-scale span {{ position:absolute; top:0; white-space:nowrap; }}
.cl-score {{ padding-bottom:6px; }}
.cl-facts {{ display:grid; grid-template-columns: 1fr 1fr; gap:8px 16px; margin-top:12px; }}
.cl-fact .k {{ font-size:.74rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.05em; font-weight:600; }}
.cl-fact .v {{ font-size:.95rem; color:{INK}; font-weight:600; }}

/* patient header + profile */
.cl-phead {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }}
.cl-phead .id {{ font-size:1.45rem; font-weight:800; color:{INK}; letter-spacing:-0.01em; }}
.cl-phead .meta {{ font-size:.86rem; color:{INK_2}; }}
.cl-prof h5 {{ font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; color:{MUTED}; margin:12px 0 4px 0; font-weight:700; }}
.cl-prof .row {{ display:flex; justify-content:space-between; gap:12px; padding:5px 0; border-bottom:1px solid #f0efea; font-size:.86rem; }}
.cl-prof .row span:first-child {{ color:{INK_2}; }}
.cl-prof .row span:last-child {{ color:{INK}; font-weight:600; text-align:right; }}

/* review note */
.cl-note .sum {{ font-size:.95rem; color:{INK}; line-height:1.55; margin:8px 0 10px 0; }}
.cl-act {{ display:flex; gap:12px; padding:10px 0; border-top:1px solid #f0efea; }}
.cl-act .num {{ flex:none; width:24px; height:24px; border-radius:50%; background:{NAVY}; color:#fff; font-size:.78rem;
  font-weight:700; display:flex; align-items:center; justify-content:center; margin-top:1px; }}
.cl-act .a {{ font-weight:700; color:{INK}; font-size:.9rem; }}
.cl-act .w {{ color:{INK_2}; font-size:.85rem; }}
.cl-callout {{ border-radius:12px; padding:10px 14px; background:#fff8e6; border:1px solid #f3dfa6; color:#5c4300;
  font-size:.84rem; margin: 2px 0 14px 0; }}

/* tables + tabs */
[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{ padding: 6px 12px; border-radius: 8px 8px 0 0; }}
div[data-testid="stExpander"] details {{ background:{CARD}; border-radius:12px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- components
def esc(x) -> str:
    return html.escape(str(x))


def hero(eyebrow: str, title: str, subtitle: str, chips: list[str] | None = None):
    chip_html = "".join(f'<span class="cl-chip">{esc(c)}</span>' for c in (chips or []))
    st.markdown(f'<div class="cl-hero"><div class="eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p>' + (f'<div class="cl-chips">{chip_html}</div>' if chip_html else "")
                + '</div>', unsafe_allow_html=True)


def section(title: str, sub: str | None = None):
    st.markdown(f'<div class="cl-sec"><h3>{esc(title)}</h3>' + (f'<p>{esc(sub)}</p>' if sub else "") + '</div>',
                unsafe_allow_html=True)


def card_title(title: str, sub: str | None = None):
    st.markdown(f'<div class="cl-card-title">{esc(title)}</div>'
                + (f'<div class="cl-card-sub">{esc(sub)}</div>' if sub else ""), unsafe_allow_html=True)


def kpis(items: list[dict], cols: int | None = None):
    """items: {label, value, sub?, accent?}; cols fixes the number of columns."""
    cells = "".join(
        f'<div class="cl-kpi" style="--accent:{i.get("accent", NAVY_2)}"><div class="lab">{esc(i["label"])}</div>'
        f'<div class="val">{esc(i["value"])}</div>'
        + (f'<div class="sub">{esc(i["sub"])}</div>' if i.get("sub") else "") + '</div>' for i in items)
    style = f' style="grid-template-columns:repeat({cols},1fr)"' if cols else ""
    st.markdown(f'<div class="cl-kpis"{style}>{cells}</div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "mute") -> str:
    return f'<span class="cl-badge {kind}">{esc(text)}</span>'


def score_card(label: str, value: float, cut: float | None, color: str, cut_label: str, facts: list[tuple[str, str]],
               badges: str = ""):
    """Large probability + a bullet bar (fill = score, black tick = decision cut-off) + a 2x2 fact grid."""
    v = max(0.0, min(1.0, float(value)))
    cut_html = (f'<div class="cl-cut" style="left:calc({100 * cut:.2f}% - 1px)" title="{esc(cut_label)}"></div>'
                if cut is not None else "")
    fact_html = "".join(f'<div class="cl-fact"><div class="k">{esc(k)}</div><div class="v">{esc(val)}</div></div>'
                        for k, val in facts)
    st.markdown(
        f'<div class="cl-score"><div class="lab">{esc(label)}</div>'
        f'<div class="top"><div class="big">{100 * v:.1f}%</div><div>{badges}</div></div>'
        f'<div class="cl-track"><div class="cl-fill" style="width:{100 * v:.2f}%;background:{color}"></div>{cut_html}</div>'
        f'<div class="cl-scale"><span style="left:0">0%</span>'
        + (f'<span style="left:{100 * cut:.2f}%;transform:translateX(-50%);color:{INK};font-weight:600">{esc(cut_label)}</span>'
           if cut is not None and 0.12 < cut < 0.88 else
           f'<span style="left:{100 * cut:.2f}%;color:{INK};font-weight:600">{esc(cut_label)}</span>' if cut is not None else "")
        + '<span style="right:0">100%</span></div>'
        f'<div class="cl-facts">{fact_html}</div></div>', unsafe_allow_html=True)


def side_status(items: dict[str, bool]):
    rows = "".join(f'<div class="cl-status"><span class="dot" style="background:{GOOD if ok else WARN}"></span>'
                   f'{esc(k)}{"" if ok else " (pending)"}</div>' for k, ok in items.items())
    st.markdown(rows, unsafe_allow_html=True)
