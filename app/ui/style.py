"""Colours, text helpers and the small visual building blocks every page uses."""
from __future__ import annotations

import html
import re

import streamlit as st

# The look: a navy frame (sidebar), a soft grey page, and every block on a white card.
NAVY = "#1c2b45"          # the frame and the headings
PAGE = "#f3f5f9"          # page background (softer than pure white on a projector)
SURFACE = "#ffffff"       # cards: charts, numbers, comments
BORDER = "#dfe4ec"        # card outlines
INK = "#1b2433"           # main text
INK2 = "#4a5568"          # secondary text
MUTED = "#8a94a6"         # axis labels, reference lines
GRID = "#edf0f5"          # hairline gridlines
AXIS = "#cfd6e0"          # baselines
GOOD, BAD = "#0ca30c", "#d03b3b"   # gains and costs (waterfall only)

# One colour per entity, used on every chart (never by rank). Checked with the colour-blindness validator on white:
# every pair of neighbouring sleeves and every pair of portfolios passes.
COLORS = {
    "Equities": "#2a78d6",
    "Bonds": "#1baf7a",
    "Gold": "#eda100",
    "Month-end strategy": "#e34948",          # red: clearly apart from equities' blue
    "Our mandate": "#eb6834",
    "60/40 (the plan today)": "#8a8f98",      # neutral grey: the benchmark
    "Bonds (the alternative)": "#1baf7a",
    "Equities (what was sold)": "#2a78d6",
    "money": "#9aa3b2",
    "risk": "#eb6834",
}
# Ordered cases: harsh -> optimistic, one hue light -> dark (validated as an ordered ramp on white).
CASE_COLORS = {"neutral": "#f19a72", "risk_parity": "#eb6834", "history": "#a63d12"}

GLOSSARY = {
    "tbills": "3-month US Treasury bills: the safest dollar investment. 'Over T-bills' means the return "
              "on top of what T-bills pay (3.91% a year today).",
    "volatility": "How much the value typically swings in a year. 7% volatility means a normal year lands "
                  "within about ±7% of the expected result.",
    "beta": "How much the mandate moves when the stock market moves. 0.28 means: if equities fall 10%, "
            "the mandate tends to fall about 2.8% because of it.",
    "sharpe": "Return over T-bills divided by volatility: return earned per unit of risk. "
              "The world stock-and-bond market earns about 0.35 over the long run.",
    "cvar": "Bad-year loss: the average result of the worst 1 year in 20 (CVaR 95%), "
            "measured against T-bills.",
    "worst_fall": "The largest drop from a high point to a later low point (peak-to-trough) "
                  "within the period.",
    "exposure": "How much market exposure the futures give, as a share of the money. 1.04× means "
                "$1.04 of exposure for each $1 managed; the $1 itself stays in T-bills.",
    "risk_share": "The part of the mandate's ups and downs that each building block causes. "
                  "They add up to 100%.",
    "funding": "Assets divided by the pensions owed. 95% means the plan holds 95 cents for every "
               "dollar it has promised.",
    "duration": "Sensitivity to interest rates: with 3.1 years, a 1% rise in rates costs about 3.1%.",
}

CSS = """
<style>
/* ---- page structure: a soft grey page, sections separated by a hairline, everything on white cards ---- */
.block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -.01em; color: #1c2b45;}
[data-testid="stMainBlockContainer"] h3 {margin-top: 1.2rem; padding-top: 1.1rem; border-top: 1px solid #dfe4ec;}
.card-shadow {box-shadow: 0 1px 2px rgba(16,24,40,.05);}

/* ---- the one-sentence headline of each page ---- */
.pm-headline {font-size: 1.15rem; line-height: 1.5; font-weight: 600; color: #1c2b45; margin: .3rem 0 1.2rem;
  padding: .85rem 1.15rem; border-radius: 10px; background: #ffffff; border: 1px solid #dfe4ec;
  border-left: 5px solid #eb6834; box-shadow: 0 1px 2px rgba(16,24,40,.05);}

/* ---- "What this means for you" cards ---- */
.pm-comment {background: #ffffff; border: 1px solid #dfe4ec; border-left: 4px solid #2c5a9e;
  padding: .75rem 1rem; border-radius: 10px; margin: 0 0 .9rem; line-height: 1.55; color: #3b4658;
  box-shadow: 0 1px 2px rgba(16,24,40,.05);}
.pm-comment b {color: #1b2433;}
.pm-comment .lbl {display:block; font-size: .7rem; font-weight: 700; letter-spacing: .07em;
  text-transform: uppercase; color: #6b778c; margin-bottom: .25rem;}
.pm-disclosure {border-left-color: #1c2b45; background: #eef2f8;}
.pm-history {border-left-color: #c98500; background: #fffaf0;}
.pm-warn {border-left-color: #d03b3b; background: #fff6f5;}
.pm-tag {display:inline-block; font-size:.7rem; font-weight:700; letter-spacing:.06em; color: #7a4f00;
  padding:.18rem .65rem; border-radius: 999px; background: #fdf0d5; border: 1px solid #f3d9a4; margin-bottom:.5rem;}

/* ---- number tiles, charts, tables and boxes as white cards ---- */
div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #dfe4ec; border-radius: 10px;
  padding: .75rem .95rem; box-shadow: 0 1px 2px rgba(16,24,40,.05); height: 100%;}
div[data-testid="stMetricValue"] {font-size: 1.55rem; color: #1c2b45;}
div[data-testid="stMetricLabel"] p {color: #5b677a;}
div[data-testid="stPlotlyChart"] {background: #ffffff; border: 1px solid #dfe4ec; border-radius: 10px;
  padding: .35rem .5rem; box-shadow: 0 1px 2px rgba(16,24,40,.05);}
div[data-testid="stDataFrame"] {background: #ffffff; border-radius: 10px; box-shadow: 0 1px 2px rgba(16,24,40,.05);}
div[data-testid="stExpander"] details {background: #ffffff; border-radius: 10px;}
div[data-testid="stAlert"] {border-radius: 10px;}

/* ---- the navy sidebar ---- */
section[data-testid="stSidebar"] h3 {color: #ffffff;}
section[data-testid="stSidebar"] div[data-testid="stExpander"] details {background: #26395c;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _md(text: str) -> str:
    """Escape HTML, then allow **bold** and *italic* inside our custom boxes."""
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<i>\1</i>", t)
    return t.replace("\n", "<br>")


def headline(text: str) -> None:
    st.markdown(f'<div class="pm-headline">{_md(text)}</div>', unsafe_allow_html=True)


def comment(text: str, label: str = "What this means for you", kind: str = "") -> None:
    cls = {"disclosure": "pm-disclosure", "history": "pm-history", "warn": "pm-warn"}.get(kind, "")
    st.markdown(f'<div class="pm-comment {cls}"><span class="lbl">{html.escape(label)}</span>{_md(text)}</div>',
                unsafe_allow_html=True)


def history_tag() -> None:
    st.markdown('<span class="pm-tag">HISTORY — WHAT HAPPENED, NOT A FORECAST</span>', unsafe_allow_html=True)


def show_data(df, fmt: str | dict = "{:.1%}", label: str = "Show data") -> None:
    """The numbers behind a chart, in a closed box under it (for the exact figure in Q&A)."""
    with st.expander(label):
        st.dataframe(df.style.format(fmt, na_rep="–"), width="stretch")


# ---------------------------------------------------------------------------------------
# Number formatting
# ---------------------------------------------------------------------------------------
def pct(x: float, d: int = 1, signed: bool = False) -> str:
    if x is None or x != x:
        return "–"
    s = f"{x * 100:+.{d}f}%" if signed else f"{x * 100:.{d}f}%"
    return s.replace("-", "−")


def tb(x: float, d: int = 1) -> str:
    """'T-bills + 1.8%' style."""
    if x != x:
        return "–"
    sign = "+" if x >= 0 else "−"
    return f"T-bills {sign} {abs(x) * 100:.{d}f}%"


def money(m: float, d: int = 1) -> str:
    """Millions of dollars -> '$2.1M' / '$2.0bn'."""
    if m != m:
        return "–"
    sign = "−" if m < 0 else ""
    m = abs(m)
    return f"{sign}${m / 1000:.{max(d, 1)}f}bn" if m >= 1000 else f"{sign}${m:.{d}f}M"


def odds(p: float) -> str:
    """0.70 -> '70% (7 in 10)'."""
    return f"{p * 100:.0f}% (about {round(p * 10):.0f} in 10)"


def ratio(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}×"


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------
def show_df(df, column_config: dict | None = None, pct_decimals: int = 1, max_rows: int = 20, **kwargs) -> None:
    """st.dataframe with one-decimal percentages (−12.6% not -12.63%) and every row visible.

    Number columns declared with format="percent" are shown through a pandas Styler so
    sorting still uses the real values.
    """
    column_config = dict(column_config or {})
    fmt = {}
    for col, cfg in list(column_config.items()):
        if isinstance(cfg, dict) and cfg.get("type_config", {}).get("type") == "number" \
                and cfg["type_config"].get("format") == "percent":
            fmt[col] = lambda v, d=pct_decimals: pct(v, d)
            column_config[col] = cfg["label"]
    data = df.style.format(fmt, na_rep="–") if fmt else df
    kwargs.setdefault("width", "stretch")
    kwargs.setdefault("height", 35 * (min(len(df), max_rows) + 1) + 3)
    st.dataframe(data, column_config=column_config, **kwargs)
