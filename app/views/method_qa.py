"""Page 7 · Method & Q&A — course methods, commitments, limitations, and live answers."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import backend, state
from ui.style import comment, money, pct, tb, show_df


def render() -> None:
    inp = state.current_inputs()
    p = backend.call("portfolio", inp)
    obj = backend.call("objective", inp)
    cmp = backend.call("compare_cases", inp)
    f = backend.call("strategy_facts", inp)
    cr = backend.call("crisis_replays", inp)["table"].set_index("crisis")
    wf = backend.call("whole_fund", inp)
    zero = backend.call("simulate", backend.with_changes(inp, edge_kept=0.0, case="neutral"))["summary"]
    e = cmp["expected"]
    gfc = cr.iloc[0]
    y22 = cr.loc[[i for i in cr.index if "2022" in i][0]]
    md = wf["table"].loc["Sell them, hire our mandate"]
    gold = p["holdings"].set_index("sleeve").loc["Gold"]
    # the volatility at which the beta limit starts to decide (volatility grows in proportion to exposure)
    vol_at_beta_limit = p["ex_ante_vol"] * p["candidates"]["beta limit"] / p["gross_exposure"]

    st.title("Method & Q&A")
    tabs = st.tabs(["❓ Questions you may ask", "🎓 How we built it", "🤝 What we owe you", "⚠️ Limitations",
                    "∑ Formulas"])

    with tabs[0]:
        st.caption("Answers use the live numbers from your current settings.")
        qa = [
            ("Why only T-bills + 2%? Others advertise 3–4%.",
             f"Your funding needs {tb(obj['required_over_tbills'], 2)} from the whole fund and the rest of the fund "
             f"covers it. This money's competitor is bonds. 2% at {pct(inp.vol_target)} volatility is a Sharpe of "
             f"{obj['sharpe_for_objective']:.2f}; 3% would need {obj['sharpe_for_3pct']:.2f}, more than the world market."),
            ("How do you know you'll earn that much?",
             f"We don't. We show three futures — {tb(e.iloc[0])}, {tb(e.iloc[1])}, {tb(e.iloc[2])} — and the odds in "
             "each. The neutral one is simply what fair pricing implies."),
            ("In the neutral case you don't even reach your own objective.",
             f"Correct when it is below 2%, and we say it: the neutral case is built so diversification earns nothing "
             f"extra. Even there the mandate beats bonds in {pct(cmp['p_beat_bonds'].iloc[0], 0)} of futures and adds "
             f"{money(md.vs_bonds_m)} a year."),
            ("Your backtest says Sharpe 0.9 — why expect less?",
             "Same risk, different return assumption. The gap is our strategy's past, gold's ×12.5 since 2002, and "
             "strong equity and bond markets. We assume none of it repeats (page *Safety & history*)."),
            ("Why risk budgeting and not mean–variance?",
             "Our return forecasts failed out of sample, and the optimizer swings from 0% to about half the money in "
             "bonds depending on the assumption. Risk budgeting needs only the risk model and maps onto your "
             "40% limit."),
            ("Isn't the strategy an overfit backtest?",
             f"No. The rules were fixed in advance, never optimised, and frozen before a sealed test (Sharpe "
             f"{f['sealed_sharpe']:.2f}). The same rules work in four other countries, and the deflated Sharpe ratio, "
             f"which allows for every variant ever tested, is {f['deflated_sharpe']:.3f}. We still size it with "
             f"care: {pct(inp.strategy_risk_share, 0)} of the risk needs a Sharpe of only "
             f"{f['required_sharpe'][0.35]:.2f}, and even with zero edge the mandate expects {tb(zero['expected'])} "
             f"and beats bonds in {pct(zero['p_beat_bonds'], 0)} of futures (neutral)."),
            ("You're putting your own strategy in our mandate.",
             "Yes, disclosed. Fixed risk budget, flat fee, no performance fee, separate reporting, switch-off rule — "
             "and you can set it to 0% in the sidebar."),
            ("Why so much gold?",
             f"{pct(gold['risk_share'], 0)} of the risk is only {pct(gold['exposure'], 0)} of the "
             "money. Gold is the sleeve that holds up when stocks and bonds fall together (2022). In the neutral case "
             "we assume it earns little, not its past 10%."),
            ("What about leverage?",
             f"{p['gross_exposure']:.2f}× today, capped at {inp.exposure_cap:.2f}× (your limit 2×), exchange-traded "
             f"only, T-bills cover the margin {p['margin_cover']:.0f}×."),
            ("Why should I believe your simulation?",
             "Its risk is real history — crashes, fat tails, correlation breaks. Its returns are stated assumptions "
             "you can change in the sidebar. It does not predict; it gives odds under each assumption."),
            ("What if stocks and bonds fall together again?",
             f"2022 replayed: {pct(y22.mandate_worst)} vs bonds {pct(y22.bonds_worst)} and the 60/40 "
             f"{pct(y22.sixty_forty_worst)}. Gold and the low equity weight do the work."),
            ("What if your strategy stops working?",
             f"With zero edge: {tb(zero['expected'])} expected, beats bonds {pct(zero['p_beat_bonds'], 0)} (neutral). "
             "The review rule switches it off after a bad year."),
            ("You set the 20% stress limit after seeing the 2008 result.",
             f"Yes: we moved to peak-to-trough (the stricter measure) and set 20%. 2008 today: {pct(gfc.mandate_worst)}. "
             "If you prefer 15%, lower the volatility target in the sidebar and watch the compliance table."),
            ("How does this interact with our LDI hedge?",
             f"Duration {p['duration']:.1f} years (limit 4), reported monthly; your LDI manager can offset it."),
            ("Capacity?",
             f"{money(f['capacity_m'], 0)} with futures vs a {money(f['position_m'], 0)} position; ETFs alone would "
             f"allow about {money(f['capacity_etf_m'], 0)}."),
            ("What if we asked for 8% volatility?",
             f"Set it in the sidebar: the beta limit takes over at about {pct(vol_at_beta_limit)}, so asking for more "
             f"changes very little. Today the size is set by the {p['binding']}."),
        ]
        for q, a in qa:
            with st.expander(q):
                st.markdown(a)

    with tabs[1]:
        show_df(pd.DataFrame([
            ("LN1–2 Mean–variance, risk, Sharpe", "The size rule, the optimizer comparison, every risk number"),
            ("LN3 Covariance estimation", "Ledoit–Wolf constant-correlation shrinkage, 5 years of daily data"),
            ("LN4 Black–Litterman", "The neutral case, 'how much belief does 10% need', the 20% trust"),
            ("LN5–6 Risk budgeting / ERC", "The portfolio itself (30/30/30/10) and the 40% guideline"),
            ("Turnover management", "Monthly rebalancing, 2% no-trade band, 5 bp per unit of turnover"),
            ("Beyond the course (labelled)", "Block-bootstrap Monte Carlo, CVaR, funding arithmetic, walk-forward, "
                                             "crisis replays"),
        ], columns=["Course method", "Used for"]), hide_index=True, width="stretch")
        comment("1. **Measure risk** — Ledoit–Wolf covariance of the last 5 years of daily returns.\n"
                "2. **Budget risk, not money** — weights at which each sleeve causes its fixed share of the risk.\n"
                "3. **Size it** — exposure = the smallest of (volatility target ÷ volatility, exposure cap, "
                "beta limit ÷ beta).\n4. **Hold it with futures** — the money in T-bills, rebalanced monthly.",
                label="The four rules, every month")

    with tabs[2]:
        comment("• **No promises** — only odds under stated assumptions.\n"
                "• **History shown as history**, never as the forecast.\n"
                "• **Conflict of interest disclosed** — our own strategy, capped by a risk budget, flat fee, reported "
                "separately, removable.\n"
                "• **Limits stated plainly** — the length of the live record, the development period, stand-in data, "
                "simplified liabilities.\n"
                "• **Your interest first** — the objective comes from your funding need, the fee is below your limit, "
                "liquidity is weekly.", label="Our commitments")
        m = st.columns(3)
        m[0].metric("Fee", pct(inp.fee, 2) + " flat")
        m[1].metric("Reporting", "Monthly factsheet")
        m[2].metric("Dealing", "Weekly")

    with tabs[3]:
        show_df(pd.DataFrame([
            ("Liabilities simplified", "Surplus risk is what a pension really manages",
             "Simulate liabilities with rates"),
            ("Stand-in data (ETFs, a bond fund)", "Futures returns differ slightly", "Exchange futures data"),
            ("2002–26 history only", "No 1970s-style inflation", "Longer histories, regime-switching"),
            ("T-bill rate fixed in the simulation", "Real cash rates move", "Simulate the short rate"),
            ("Approximate equilibrium inputs", "They set the neutral case", "Sliders let you change them"),
            ("A 3.7-year live record", "Too short to pin the edge down precisely",
             "Small sleeve, monthly report, review rule"),
            ("Risk understated in calm periods", "Leverage would creep up", "The 1.25× operating cap"),
        ], columns=["Limitation", "Why it matters", "With more time"]), hide_index=True, width="stretch")
        st.caption("Academic project with a fictional client. Not investment advice.")

    with tabs[4]:
        st.markdown("**Risk contribution (Euler)**")
        st.latex(r"\text{share}_i = \frac{w_i(\Sigma w)_i}{w^\top \Sigma w}")
        st.markdown("**Risk budgeting**")
        st.latex(r"\min_{y>0}\ \tfrac12 y^\top\Sigma y-\sum_i b_i\ln y_i,\qquad w=y/\textstyle\sum y")
        st.markdown("**Size rule**")
        st.latex(rf"L=\min\!\left(\frac{{\sigma^*}}{{\sigma(w)}},\ {inp.exposure_cap:.2f},\ "
                 rf"\frac{{{inp.beta_cap:.2f}}}{{\beta(w)}}\right)")
        st.markdown("**Equilibrium (neutral case)**")
        st.latex(r"\pi=\delta\,\Sigma\,w_m,\qquad \delta = SR_m/\sigma_m")
        st.markdown("**Simulation**")
        st.latex(r"r^{sim}_t = r^{hist}_{b(t)}-\bar r^{hist}+\mu/12")
        st.markdown("**Funding**")
        st.latex(r"A\leftarrow A(1+r)+C-B,\qquad L\leftarrow L(1+d)+N-B")
