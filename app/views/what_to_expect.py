"""Page 4 · What to expect — odds under three stated futures (the live page in the pitch)."""
from __future__ import annotations

import streamlit as st

from ui import backend, charts, state
from ui.style import COLORS, GLOSSARY, comment, headline, money, odds, pct, tb, show_data, show_df

def case_text(inp) -> str:
    """The plain-words description of the selected future, with the live assumption in it."""
    return {
        "neutral": "**Markets are fairly priced** (Black–Litterman equilibrium, world market Sharpe "
                   f"{inp.market_sharpe:.2f}). Each market earns only for the risk it adds to the world portfolio, so "
                   "diversification earns nothing extra. *This is the harshest case for us.*",
        "risk_parity": "**Every market earns the same return per unit of risk** (Sharpe "
                       f"{inp.rp_sharpe:.2f}). This is the premise under which balancing risk is the best you can do.",
        "history": "**The future looks like 2002–2026.** Every sleeve earns its past average — including gold's "
                   "×12.5 and our strategy's full record. *The optimistic bound: shown, never promised.*",
    }[inp.case]


def render() -> None:
    inp = state.current_inputs()
    sim = backend.call("simulate", inp)
    s = sim["summary"]

    st.title("What to expect")
    comment(case_text(inp) + "\n\nChange the assumption in the sidebar: **the weights do not move, only "
            "the odds do.** Every case keeps history's real risk — crashes and correlation breaks included.",
            label=f"The future we assume: {backend.CASES[inp.case]}",
            kind="history" if inp.case == "history" else "")
    headline(f"We expect **{tb(s['expected'])} a year**. That beats bonds in **{odds(s['p_beat_bonds'])}** "
             f"five-year futures and reaches your T-bills + 2% objective in **{pct(s['p_objective'], 0)}** of them.")

    m = st.columns(5)
    m[0].metric("Expected a year", tb(s["expected"]), help=GLOSSARY["tbills"] + " After fees and costs.")
    m[1].metric("Reaches T-bills + 2%", pct(s["p_objective"], 0), help="Share of 5-year futures at or above the objective.")
    m[2].metric("Beats bonds", pct(s["p_beat_bonds"], 0), help="Share of 5-year futures in which the mandate beats "
                                                                "buying bonds in the same future.")
    m[3].metric("Bad-year loss (1 in 20)", pct(s["cvar95_1y"]), help=GLOSSARY["cvar"] + " Your limit: −15%.")
    m[4].metric("Worst fall in 5 years (1 in 20)", pct(s["worst_fall_1in20"]), help=GLOSSARY["worst_fall"])

    # --- Fan ----------------------------------------------------------------------------------
    st.subheader(f"Your {money(inp.mandate_size_m, 0)} over the next five years")
    fan = sim["fan"]
    end = fan.iloc[-1]
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.fan(fan, inp.mandate_size_m, f"{inp.n_paths:,} simulated futures"),
                        width="stretch")
        yearly = fan[fan.month % 12 == 0].set_index("month").rename(index=lambda m: f"Year {m // 12}")
        show_data(yearly.rename(columns={"p5": "1 in 20 (low)", "p25": "1 in 4 (low)", "p50": "Middle",
                                         "p75": "1 in 4 (high)", "p95": "1 in 20 (high)", "tbills": "T-bills",
                                         "objective": "Objective"}), fmt="${:,.0f}M")
    with c2:
        comment(f"After five years, the middle future ends at **{money(end.p50, 0)}**. Half the futures end between "
                f"{money(end.p25, 0)} and {money(end.p75, 0)}; nine in ten between {money(end.p5, 0)} and "
                f"{money(end.p95, 0)}.\n\nFor comparison, T-bills alone would give {money(end.tbills, 0)} and the "
                f"objective {money(end.objective, 0)}.")
        comment(f"A 5-year result between **{tb(s['p5_5y'])}** (bad case, 1 in 20) and **{tb(s['p95_5y'])}** (good "
                f"case) a year. Below T-bills in {pct(s['p_below_tbills'], 0)} of futures. A fall of more than 20% "
                f"at some point happens in {pct(s['p_fall_over_20'], 1)} of futures.", label="The range, in numbers")

    # --- Distribution ---------------------------------------------------------------------------
    st.subheader("Our mandate vs simply buying bonds")
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.outcome_hist(sim["outcomes_5y"], sim["bonds_outcomes_5y"], 0.02,
                                            "Five-year result, a year over T-bills, across all futures"),
                        width="stretch")
    with c2:
        comment(f"Each bar is a share of the simulated futures. In the same futures, our mandate beats bonds "
                f"{pct(s['p_beat_bonds'], 0)} of the time, by a median of **{pct(s['median_lead_over_bonds'], 1)} a "
                f"year** (about {money(s['median_lead_over_bonds'] * inp.mandate_size_m)} a year on "
                f"{money(inp.mandate_size_m, 0)}).\n\nOur spread is wider than bonds' — that is the price of the "
                "extra return — but your guidelines cap how wide.")

    # --- Three futures --------------------------------------------------------------------------
    st.subheader("The same mandate under three futures")
    cmp = backend.call("compare_cases", inp)
    keys = list(backend.CASES)
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.case_bars(cmp, keys, {"p_objective": "Reaches T-bills + 2%",
                                                    "p_beat_bonds": "Beats bonds",
                                                    "p_below_tbills": "Below T-bills"},
                                         "Odds over five years"), width="stretch")
    with c2:
        e = cmp["expected"]
        comment(f"Expected: **{tb(e.iloc[0])}** (neutral), **{tb(e.iloc[1])}** (risk parity), "
                f"**{tb(e.iloc[2])}** (history repeats).\n\n"
                f"Even in the harshest case the mandate beats bonds in {pct(cmp['p_beat_bonds'].iloc[0], 0)} of "
                "futures. "
                + ("In that case we expect slightly *below* the 2% objective — we say so openly: the objective is an "
                   "aim, and the neutral case is built to be unfavourable to diversifiers."
                   if e.iloc[0] < 0.02 else "In every case the expected return reaches the objective.")
                + "\n\n**Risk barely changes between cases**: the bad-year loss stays between "
                  f"{pct(cmp['cvar95_1y'].min())} and {pct(cmp['cvar95_1y'].max())}.")
    show_df(cmp[["expected", "median_5y", "p_objective", "p_beat_bonds", "p_below_tbills", "cvar95_1y",
                      "worst_fall_1in20"]], width="stretch",
                 column_config={
                     "expected": st.column_config.NumberColumn("Expected over T-bills", format="percent"),
                     "median_5y": st.column_config.NumberColumn("Middle 5-yr result", format="percent"),
                     "p_objective": st.column_config.NumberColumn("Reaches T-bills + 2%", format="percent"),
                     "p_beat_bonds": st.column_config.NumberColumn("Beats bonds", format="percent"),
                     "p_below_tbills": st.column_config.NumberColumn("Below T-bills", format="percent"),
                     "cvar95_1y": st.column_config.NumberColumn("Bad-year loss (1 in 20)", format="percent"),
                     "worst_fall_1in20": st.column_config.NumberColumn("Worst fall (1 in 20)", format="percent"),
                 })
    if inp.case != "history":
        st.caption(f"Our strategy counted at {pct(inp.edge_kept, 0)} of its sealed-test edge in the first two cases.")

    # --- Where the return comes from ------------------------------------------------------------
    st.subheader("Where the expected return comes from")
    att = backend.call("return_attribution", inp)
    er = backend.call("expected_returns", inp)
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.waterfall(list(att["item"]), list(att["contribution"]),
                                         f"Building up the expected return ({backend.CASES[inp.case]})",
                                         "Expected over T-bills"), width="stretch")
    with c2:
        top = att.iloc[:4].sort_values("contribution", ascending=False).iloc[0]
        comment(f"Mandate return = each sleeve's exposure × its assumed return, minus our "
                f"{pct(inp.fee, 2)} fee and the financing cost. The biggest contributor under this assumption is "
                f"**{top['item'].lower()}** ({pct(top['contribution'], 2, True)} a year).", label="How to read the chart")
    st.markdown("**Each sleeve's expected return over T-bills, a year, under each assumption**")
    show_df(er.rename(columns=backend.CASES),
            column_config={c: st.column_config.NumberColumn(c, format="percent") for c in backend.CASES.values()})

    with st.expander("How the simulation works, in plain words"):
        st.markdown(
            f"- We build {inp.n_paths:,} possible five-year futures, month by month.\n"
            f"- Each simulated month is a **real month from 2002–2026**, drawn in runs of about "
            f"{inp.block_mean_months:.0f} months so that crashes and recoveries stay together.\n"
            "- We then **shift every sleeve's average** to the assumed return, so the risk is history's but the "
            "return is the stated assumption — not the past.\n"
            "- In the neutral and risk-parity cases our strategy's months are drawn **separately** from the markets', "
            "so its past crisis gains cannot help.\n"
            f"- Our {pct(inp.fee, 2)} fee and the financing cost are deducted every month; T-bills earn "
            f"{pct(inp.tbill_rate, 2)}.")
