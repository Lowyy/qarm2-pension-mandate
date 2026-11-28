"""Page 5 · Safety & history — crises, shocks, what the rules did, and why history is not the forecast."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import backend, charts, state
from ui.style import COLORS, comment, headline, history_tag, pct, tb, show_data, show_df


def render() -> None:
    inp = state.current_inputs()
    cr = backend.call("crisis_replays", inp)
    t = cr["table"].set_index("crisis")
    gfc = t.iloc[0]

    st.title("Safety & history")
    headline(f"In the worst crisis of the last 20 years, our mandate's deepest fall was **{pct(gfc.mandate_worst)}** — "
             f"against **{pct(gfc.sixty_forty_worst)}** for your 60/40.")

    tabs = st.tabs(["🌪️ Real crises replayed", "⚡ Imagined shocks", "📜 What the rules did since 2003",
                    "🔍 Why we don't forecast the past"])

    # --- Crises ---------------------------------------------------------------------------------
    with tabs[0]:
        st.caption("Today's weights held through each episode, day by day. These are scenarios for today's "
                   "portfolio, not a track record.")
        choice = st.radio("Crisis", list(t.index), horizontal=True, key="crisis_pick",
                          label_visibility="collapsed")
        row = t.loc[choice]
        c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
        with c1:
            st.plotly_chart(charts.lines(cr["paths"][choice], f"{choice}: value vs the start"),
                            width="stretch")
            show_data(cr["paths"][choice].resample("W").last().rename(index=lambda d: d.date()))
        with c2:
            helped = row.mandate_no_strategy_worst < row.mandate_worst
            comment(f"Deepest fall: **{pct(row.mandate_worst)}** for our mandate (it ended at "
                    f"{pct(row.mandate_end)}), against {pct(row.sixty_forty_worst)} for the 60/40 and "
                    f"{pct(row.bonds_worst)} for bonds.\n\n"
                    f"Our strategy {'**helped**' if helped else 'lost a little'} here: without it the fall would "
                    f"have been {pct(row.mandate_no_strategy_worst)}.")
            if row.strategy_evidence != "sealed test":
                st.caption("The strategy's returns in this episode come from its development period.")
        tol = inp.stress_tolerance
        show = t[["mandate_worst", "mandate_end", "mandate_no_strategy_worst", "sixty_forty_worst", "bonds_worst",
                  "equities_worst"]]
        show_df(show, width="stretch", column_config={
            "mandate_worst": st.column_config.NumberColumn("Our mandate: deepest fall", format="percent"),
            "mandate_end": st.column_config.NumberColumn("…at the end", format="percent"),
            "mandate_no_strategy_worst": st.column_config.NumberColumn("…if our strategy earned only T-bills",
                                                                       format="percent"),
            "sixty_forty_worst": st.column_config.NumberColumn("60/40", format="percent"),
            "bonds_worst": st.column_config.NumberColumn("Bonds", format="percent"),
            "equities_worst": st.column_config.NumberColumn("Equities", format="percent"),
        })
        y22 = t.loc[[i for i in t.index if "2022" in i][0]]
        comment(f"Your guideline: no more than **{pct(tol, 0)}** peak-to-trough in 2008 and 2022. "
                f"Today: {pct(gfc.mandate_worst)} and {pct(y22.mandate_worst)} → "
                + ("**both pass**." if min(gfc.mandate_worst, y22.mandate_worst) >= -tol else "**a limit is breached**.")
                + f"\n\nIn 2022, when stocks *and* bonds fell, the mandate fell {pct(y22.mandate_worst)} against "
                  f"{pct(y22.bonds_worst)} for bonds: gold and the small equity weight did the work.",
                label="Against your limit")

    # --- Shocks ---------------------------------------------------------------------------------
    with tabs[1]:
        st.caption("One-off shocks, harsh on our strategy on purpose: it is assumed to take its worst-ever fall at "
                   "the same time as everything else.")
        hs = backend.call("hypothetical_shocks", inp)
        show_df(hs, hide_index=True, width="stretch", column_config={
            "shock": "Shock",
            "shock_equities": st.column_config.NumberColumn("Equities", format="percent"),
            "shock_bonds": st.column_config.NumberColumn("Bonds", format="percent"),
            "shock_gold": st.column_config.NumberColumn("Gold", format="percent"),
            "shock_strategy": st.column_config.NumberColumn("Our strategy", format="percent"),
            "mandate": st.column_config.NumberColumn("→ Our mandate", format="percent"),
            "sixty_forty": st.column_config.NumberColumn("→ 60/40", format="percent"),
            "bond_alternative": st.column_config.NumberColumn("→ Bonds", format="percent"),
        })
        worse = hs[hs.mandate < hs.bond_alternative]
        if len(worse):
            comment(f"Under the '{worse.iloc[0].shock}' assumption the mandate loses slightly more than bonds "
                    f"({pct(worse.iloc[0].mandate)} vs {pct(worse.iloc[0].bond_alternative)}). We state it rather "
                    "than hide it. In every shock it loses less than the 60/40.", label="Honestly")

        st.markdown("#### Build your own shock")
        cols = st.columns(4)
        defaults = {"equities": -30, "bonds": -5, "gold": 5, "strategy": -10}
        vals = {}
        for col, (k, d) in zip(cols, defaults.items()):
            vals[k] = col.slider(k.capitalize() if k != "strategy" else "Our strategy", -60, 30, d, 1,
                                 format="%d%%", key=f"shock_{k}") / 100
        r = backend.call("shock", inp, **vals)
        m = st.columns(3)
        m[0].metric("Our mandate", pct(r["mandate"]))
        m[1].metric("Your 60/40", pct(r["sixty_forty"]))
        m[2].metric("Bonds", pct(r["bond_alternative"]))

    # --- History -------------------------------------------------------------------------------
    with tabs[2]:
        history_tag()
        bt = backend.call("backtest", inp)
        stats = bt["stats"]
        mrow, sf = stats.loc["Our mandate"], stats.loc["60/40 (the plan today)"]
        st.markdown(f"#### The rules applied month by month since 2003: **{tb(mrow.over_tbills)} a year**, "
                    f"Sharpe {mrow.sharpe:.2f}, worst fall {pct(mrow.worst_fall)}")
        c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
        with c1:
            st.plotly_chart(charts.lines(bt["growth"], "Growth of $100 (log scale)", yfmt=",.0f", log=True,
                                         ytitle="$", hover_fmt=":,.0f"), width="stretch")
            show_data(bt["growth"].resample("YE").last().rename(index=lambda d: d.year), fmt="${:,.0f}")
        with c2:
            comment(f"Every month, with only the data available that day, the rules rebuilt the portfolio and paid "
                    f"fees and costs. Result: about the same return as your 60/40 ({tb(sf.over_tbills)}) with "
                    f"**{mrow.volatility / sf.volatility:.0%} of its volatility** and a worst fall of "
                    f"{pct(mrow.worst_fall)} instead of {pct(sf.worst_fall)}.", kind="history",
                    label="What happened (not a forecast)")
            comment("Before 2023 the strategy's returns come from its development period, and the 1.25× exposure cap "
                    "was chosen with 2007–08 in mind.", label="Read with care")
        show_df(stats, width="stretch", column_config={
            "growth": st.column_config.NumberColumn("Growth a year", format="percent"),
            "over_tbills": st.column_config.NumberColumn("Over T-bills", format="percent"),
            "volatility": st.column_config.NumberColumn("Volatility", format="percent"),
            "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
            "worst_fall": st.column_config.NumberColumn("Worst fall", format="percent"),
        })
        st.markdown("#### By period")
        rows = []
        for period, d in bt["by_period"].items():
            for name, v in d.items():
                rows.append(dict(period=period, portfolio=name, **v))
        bp = pd.DataFrame(rows).pivot(index="period", columns="portfolio",
                                      values="over_tbills").reindex(list(bt["by_period"]))
        show_df(bp, width="stretch",
                     column_config={c: st.column_config.NumberColumn(c, format="percent") for c in bp.columns})
        st.caption("Return a year over T-bills.")
        st.plotly_chart(charts.grouped_years(bt["yearly"], ["Our mandate", "60/40 (the plan today)"],
                                             "Calendar-year returns"), width="stretch")
        y = bt["yearly"]
        lag = (y["Our mandate"] - y["60/40 (the plan today)"])
        comment(f"It lagged the 60/40 most in **{lag.idxmin()}** ({pct(lag.min(), 1, True)}) and helped most in "
                f"**{lag.idxmax()}** ({pct(lag.max(), 1, True)}). It will lag a 60/40 in strong equity markets — "
                "**by design**: it was built to hold up when equities don't.", kind="history",
                label="When it disappointed, when it helped")

    # --- Gap -----------------------------------------------------------------------------------------
    with tabs[3]:
        gap = backend.call("history_gap", inp)
        total = gap.gap.sum()
        hist_exp = backend.call("compare_cases", inp)["expected"]
        st.markdown(f"#### History says {tb(hist_exp.iloc[2])}; fair pricing says {tb(hist_exp.iloc[0])}. "
                    f"Where do the **{total * 100:.1f} points** come from?")
        c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
        with c1:
            st.plotly_chart(charts.hbar(list(gap.sleeve), list(gap.gap),
                                        [COLORS[s] for s in gap.sleeve],
                                        "Extra return the past gave, sleeve by sleeve (points a year)",
                                        fmt="{:+.2%}", xfmt=".1%", height=280), width="stretch")
        with c2:
            top = gap.sort_values("gap", ascending=False)
            comment(f"Same weights, same risk; only the assumed returns differ. The gap comes mostly from "
                    f"**{top.iloc[0].sleeve.lower()}** ({pct(top.iloc[0].gap, 2, True)}) and "
                    f"**{top.iloc[1].sleeve.lower()}** ({pct(top.iloc[1].gap, 2, True)}) — our strategy's strong "
                    f"past record and gold's ×12.5 since 2002.\n\n**We assume none of it repeats**, and you "
                    "can see what you get if it does.")
        show_df(gap, hide_index=True, width="stretch", column_config={
            "sleeve": "Sleeve",
            "exposure": st.column_config.NumberColumn("Exposure", format="percent"),
            "history_avg": st.column_config.NumberColumn("Earned on average 2002–26", format="percent"),
            "neutral_assumed": st.column_config.NumberColumn("Assumed in the neutral case", format="percent"),
            "gap": st.column_config.NumberColumn("Gap in the mandate's return", format="percent"),
        })
