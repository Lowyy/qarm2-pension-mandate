"""Page 6 · Your whole fund — what the $200M decision does to the $2bn."""
from __future__ import annotations

import streamlit as st

from ui import backend, charts, state
from ui.style import COLORS, comment, headline, money, pct, tb, show_df

MANDATE = "Sell them, hire our mandate"
BONDS = "Sell them, buy bonds"
KEEP = "Keep the equities (today)"


def render() -> None:
    inp = state.current_inputs()
    wf = backend.call("whole_fund", inp)
    df = wf["table"]
    md, bd, kp = df.loc[MANDATE], df.loc[BONDS], df.loc[KEEP]

    st.title("Your whole fund")
    headline(f"Most of the de-risking, part of the return back: hiring us keeps **{pct(wf['vol_cut_kept'], 0)} of the "
             f"risk cut** that bonds give, and wins back **{pct(wf['return_won_back'], 0)} of the return** the sale "
             "gives up.")
    st.caption(f"The whole {money(inp.assets_m)} fund under the '{backend.CASES[inp.case]}' assumption. "
               "The same simulated futures for all four choices.")

    m = st.columns(4)
    m[0].metric("Extra return vs buying bonds", f"{money(md.vs_bonds_m)} a year",
                help="Expected, on the whole fund.")
    m[1].metric("Fund volatility", pct(md.volatility), delta=f"{(md.volatility - kp.volatility) * 100:+.1f} pts vs today",
                delta_color="inverse")
    m[2].metric("Equities' share of the fund's risk", pct(md.equity_risk_share, 0),
                delta=f"{(md.equity_risk_share - kp.equity_risk_share) * 100:+.0f} pts vs today", delta_color="inverse")
    m[3].metric("Bad-year loss (1 in 20)", pct(md.cvar95_1y),
                delta=f"{(md.cvar95_1y - kp.cvar95_1y) * 100:+.1f} pts vs today")

    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.risk_return_scatter(df, MANDATE, f"What to do with the {money(inp.mandate_size_m, 0)}: "
                                                                "risk vs expected return"),
                        width="stretch")
    with c2:
        comment(f"**Keeping the equities** gives the most return ({tb(kp.expected, 2)}) but leaves the fund at "
                f"{pct(kp.volatility)} volatility — the risk the board wants to cut.\n\n"
                f"**Buying bonds** cuts volatility to {pct(bd.volatility)} but gives up return.\n\n"
                f"**Hiring us** sits in between: volatility {pct(md.volatility)}, expected {tb(md.expected, 2)} — "
                f"**{money(md.vs_bonds_m)} a year more than bonds**.")

    show_df(df[["expected", "vs_bonds_m", "volatility", "equity_risk_share", "cvar95_1y", "worst_fall_1in20"]],
                 width="stretch", column_config={
                     "expected": st.column_config.NumberColumn("Expected over T-bills", format="percent"),
                     "vs_bonds_m": st.column_config.NumberColumn("vs buying bonds, a year", format="$%.1fM"),
                     "volatility": st.column_config.NumberColumn("Fund volatility", format="percent"),
                     "equity_risk_share": st.column_config.ProgressColumn("Equities' share of risk", format="percent",
                                                                          min_value=0.0, max_value=1.0),
                     "cvar95_1y": st.column_config.NumberColumn("Bad-year loss (1 in 20)", format="percent"),
                     "worst_fall_1in20": st.column_config.NumberColumn("Worst fall (1 in 20)", format="percent"),
                 })

    st.subheader("The same comparison under each future")
    rows = []
    for ck, label in backend.CASES.items():
        w = backend.call("whole_fund", backend.with_changes(inp, case=ck))
        rows.append(dict(future=label, vs_bonds=w["table"].loc[MANDATE, "vs_bonds_m"],
                         won_back=w["return_won_back"], vol_cut=w["vol_cut_kept"]))
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.hbar([r["future"] for r in rows], [r["vs_bonds"] for r in rows],
                                    [COLORS["Our mandate"]] * len(rows),
                                    "Extra expected return vs buying bonds ($M a year)", fmt="${:.1f}M", xfmt=",.0f",
                                    height=240), width="stretch")
    with c2:
        comment(f"In every future the mandate is expected to add money compared with bonds, from "
                f"{money(min(r['vs_bonds'] for r in rows))} to {money(max(r['vs_bonds'] for r in rows))} a year, "
                f"while keeping about {pct(rows[0]['vol_cut'], 0)} of the de-risking.")
