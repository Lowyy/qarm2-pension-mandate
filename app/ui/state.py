"""
Every adjustable variable, its widget, and how its value survives page changes.

Each control is declared once in CONTROLS. Its value lives in st.session_state["w_<field>"]
in *display units* (e.g. 7.0 for 7%); ``current_inputs()`` converts to model units with
``scale`` and builds the ``Inputs`` object the API expects.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Callable

import streamlit as st

from ui import backend
from ui.style import GLOSSARY


@dataclass(frozen=True)
class Ctl:
    field: str
    label: str
    group: str  # "main" | "plan" | "rules" | "costs" | "market" | "simulation"
    kind: str  # "slider" | "select_slider" | "radio" | "number"
    lo: float | None = None
    hi: float | None = None
    step: float | None = None
    scale: float = 1.0  # model value = display value * scale
    fmt: str | None = None
    options: tuple | None = None
    help: str = ""
    as_int: bool = False


CONTROLS: list[Ctl] = [
    # ---- Main scenario controls (sidebar, every page) ----------------------------------
    Ctl("case", "Which future do we assume?", "main", "radio",
        options=("neutral", "risk_parity", "history"),
        help="Neutral: markets are fairly priced, diversification earns nothing extra (harsh on us). "
             "Risk parity: every market earns the same return per unit of risk. "
             "History repeats: every sleeve earns its 2002–26 average (optimistic, never promised)."),
    Ctl("edge_kept", "How much of our strategy's tested edge to count", "main", "slider",
        0, 100, 5, 0.01, "%d%%",
        help="Our month-end strategy earned 10.3% a year over T-bills in its sealed test. "
             "Statistics support counting about 20% of that. 0% = assume it earns nothing extra. "
             "(Not used in 'History repeats'.)"),
    Ctl("strategy_risk_share", "Our strategy's share of the risk", "main", "select_slider",
        scale=0.01, options=(0, 5, 10, 15),
        help="Your guidelines allow up to 15%. We propose 10%. Set 0% to remove it and see the cost."),
    Ctl("vol_target", "Target volatility", "main", "slider", 5.0, 8.0, 0.5, 0.01, "%.1f%%",
        help=GLOSSARY["volatility"] + " Your guidelines allow 5–8%."),
    # ---- The plan's facts (page 'Your plan') -------------------------------------------
    Ctl("assets_m", "Assets ($M)", "plan", "number", 1000, 5000, 50,
        help="Market value of everything the plan owns."),
    Ctl("liabilities_m", "Pensions owed, today's value ($M)", "plan", "number", 1000, 5000, 5,
        help="The value today of all pensions promised, at the discount rate."),
    Ctl("pensions_paid_m", "Pensions paid a year ($M)", "plan", "number", 0, 400, 5),
    Ctl("contributions_m", "Company contributions a year ($M)", "plan", "number", 0, 400, 5),
    Ctl("new_benefits_m", "New pensions earned a year ($M)", "plan", "number", 0, 200, 5,
        help="Pensions that working members add each year ('normal cost')."),
    Ctl("discount_rate", "Discount rate (%)", "plan", "slider", 3.0, 7.0, 0.25, 0.01, "%.2f%%",
        help="AA corporate bond yield used to value the pensions; the liabilities grow at this rate."),
    Ctl("horizon_years", "Years to be fully funded", "plan", "slider", 3, 20, 1, as_int=True),
    Ctl("tbill_rate", "T-bill rate today (%)", "plan", "slider", 0.0, 6.0, 0.05, 0.01, "%.2f%%",
        help=GLOSSARY["tbills"]),
    Ctl("mandate_size_m", "Equities sold and given to us ($M)", "plan", "slider", 50, 400, 10),
    Ctl("equity_share_today", "Equities in the fund today (%)", "plan", "slider", 40, 80, 5, 0.01, "%d%%"),
    Ctl("stress_tolerance", "Largest crisis fall the board accepts (%)", "plan", "slider", 10, 25, 1, 0.01,
        "%d%%", help="Applied to 2008 and 2022 replayed with today's weights, peak-to-trough."),
    # ---- Advanced: mandate rules ---------------------------------------------------------
    Ctl("budget_equities", "Relative risk weight: equities", "rules", "slider", 0.5, 2.0, 0.1,
        help="1 = equal. The three market sleeves share what our strategy does not use, in these proportions."),
    Ctl("budget_bonds", "Relative risk weight: bonds", "rules", "slider", 0.5, 2.0, 0.1),
    Ctl("budget_gold", "Relative risk weight: gold", "rules", "slider", 0.5, 2.0, 0.1),
    Ctl("beta_cap", "Equity beta we operate at (max)", "rules", "slider", 0.10, 0.30, 0.01,
        help=GLOSSARY["beta"] + " Your hard limit is 0.30; we keep a margin."),
    Ctl("exposure_cap", "Exposure cap we operate at (×)", "rules", "slider", 1.0, 2.0, 0.05,
        help="Your hard limit is 2×. We cap at 1.25× because calm periods understate risk."),
    # ---- Advanced: costs -------------------------------------------------------------------
    Ctl("fee", "Our fee (% a year)", "costs", "slider", 0.0, 1.0, 0.05, 0.01, "%.2f%%",
        help="Flat, no performance fee. Your limit is 0.50%."),
    Ctl("financing_spread", "Financing cost above T-bills (%)", "costs", "slider", 0.0, 1.5, 0.1, 0.01, "%.1f%%"),
    Ctl("trading_cost_bp", "Trading cost (bp per unit of turnover)", "costs", "slider", 0, 20, 1),
    # ---- Advanced: market assumptions -----------------------------------------------------
    Ctl("market_sharpe", "World market Sharpe ratio (neutral case)", "market", "slider", 0.20, 0.50, 0.01,
        help=GLOSSARY["sharpe"]),
    Ctl("rp_sharpe", "Sharpe of every sleeve (risk-parity case)", "market", "slider", 0.20, 0.50, 0.01),
    Ctl("tau", "Black–Litterman τ (trust in the prior)", "market", "slider", 0.01, 0.10, 0.01),
    Ctl("mv_equities_tn", "World equities ($tn)", "market", "slider", 40, 150, 1),
    Ctl("mv_bonds_tn", "World bonds ($tn)", "market", "slider", 10, 60, 1),
    Ctl("mv_gold_tn", "World gold ($tn)", "market", "slider", 0.0, 30.0, 0.5),
    # ---- Advanced: simulation ---------------------------------------------------------------
    Ctl("n_paths", "Number of simulated futures", "simulation", "select_slider",
        options=(1000, 2000, 5000, 10000, 20000), as_int=True,
        help="More = steadier odds, slower. 10,000 gives odds stable to about ±1 point."),
    Ctl("block_mean_months", "Average block length (months)", "simulation", "slider", 1, 12, 1,
        help="Real months are drawn in runs of this average length, so crashes stay together."),
    Ctl("cov_window_years", "Risk-model window (years)", "simulation", "slider", 2, 10, 1, as_int=True),
    Ctl("seed", "Random seed", "simulation", "number", 0, 9999, 1, as_int=True),
]
BY_FIELD = {c.field: c for c in CONTROLS}
GROUP_TITLES = {"rules": "Mandate rules", "costs": "Costs", "market": "Market assumptions",
                "simulation": "Simulation"}


def key(field: str) -> str:
    return f"w_{field}"


def _is_int(c: Ctl) -> bool:
    if c.as_int:
        return True
    if c.lo is None:
        return False
    return all(float(x).is_integer() for x in (c.lo, c.hi, c.step))


def _default_display(c: Ctl) -> Any:
    v = getattr(backend.defaults(), c.field)
    if c.kind == "radio":
        return v
    v = v / c.scale
    if c.options is not None:
        return min(c.options, key=lambda o: abs(o - v))  # snap to the nearest option
    return int(round(v)) if _is_int(c) else float(round(v, 6))


def init_state() -> None:
    """Call at the top of every run, before any widget.

    Re-assigning each key stops Streamlit from deleting widget values when the user
    switches to a page where that widget is not drawn.
    """
    for c in CONTROLS:
        k = key(c.field)
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
        else:
            st.session_state[k] = _default_display(c)


def reset_all() -> None:
    for c in CONTROLS:
        st.session_state[key(c.field)] = _default_display(c)


def reset_group(groups: tuple[str, ...]) -> None:
    for c in CONTROLS:
        if c.group in groups:
            st.session_state[key(c.field)] = _default_display(c)


def current_inputs():
    d = backend.defaults()
    vals = {}
    valid = {f.name for f in fields(d)}
    for c in CONTROLS:
        if c.field not in valid:
            continue
        v = st.session_state[key(c.field)]
        if c.kind != "radio":
            v = v * c.scale
            if c.as_int:
                v = int(round(v))
        vals[c.field] = v
    return backend.with_changes(d, **vals)


def changed_controls() -> list[Ctl]:
    return [c for c in CONTROLS if st.session_state[key(c.field)] != _default_display(c)]


# ---------------------------------------------------------------------------------------
# Drawing widgets
# ---------------------------------------------------------------------------------------
def draw(field: str, container=st, format_func: Callable | None = None, disabled: bool = False) -> None:
    c = BY_FIELD[field]
    k = key(field)
    helptext = c.help or None
    if c.kind == "radio":
        container.radio(c.label, c.options, key=k, help=helptext, disabled=disabled,
                        format_func=format_func or (lambda o: backend.CASES.get(o, o)))
    elif c.kind == "select_slider":
        container.select_slider(c.label, c.options, key=k, help=helptext, disabled=disabled,
                                format_func=format_func or (lambda o: f"{o}%" if c.scale == 0.01 else f"{o:,}"))
    elif c.kind == "slider":
        cast = int if _is_int(c) else float
        kw = dict(min_value=cast(c.lo), max_value=cast(c.hi), step=cast(c.step), key=k, help=helptext,
                  disabled=disabled)
        if c.fmt:
            kw["format"] = c.fmt
        container.slider(c.label, **kw)
    elif c.kind == "number":
        cast = int if _is_int(c) else float
        container.number_input(c.label, min_value=cast(c.lo), max_value=cast(c.hi), step=cast(c.step),
                               key=k, help=helptext, disabled=disabled)


def sidebar() -> None:
    sb = st.sidebar
    sb.markdown("### Try another scenario")
    sb.caption("These four settings change every page.")
    history_case = st.session_state[key("case")] == "history"
    for f in ("case", "edge_kept", "strategy_risk_share", "vol_target"):
        draw(f, sb, disabled=(f == "edge_kept" and history_case))     # the history case ignores the edge
    if history_case:
        sb.caption("'History repeats' uses our strategy's whole record, so the edge setting is not used.")

    with sb.expander("Advanced model settings"):
        st.caption("For the curious. Every assumption behind the numbers. Click **Apply** to recompute.")
        with st.form("advanced"):
            for g, title in GROUP_TITLES.items():
                st.markdown(f"**{title}**")
                for c in CONTROLS:
                    if c.group == g:
                        draw(c.field)
            st.form_submit_button("Apply", type="primary", width="stretch")

    changed = changed_controls()
    sb.divider()
    if changed:
        names = ", ".join(c.label.split(" (")[0].lower() for c in changed[:4])
        more = f" and {len(changed) - 4} more" if len(changed) > 4 else ""
        sb.warning(f"You have changed **{len(changed)}** setting{'s' if len(changed) > 1 else ''} "
                   f"from our proposal: {names}{more}.")
    else:
        sb.success("Showing **our proposal** (default settings).")
    sb.button("↺ Reset to our proposal", on_click=reset_all, width="stretch",
              disabled=not changed)
    sb.caption("Academic project with a fictional client. Not investment advice. "
               "Every return figure is an assumption shown as odds, never a promise.")
