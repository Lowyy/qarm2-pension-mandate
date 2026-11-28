"""Page 3 · Our strategy — the month-end sleeve, disclosed honestly."""
from __future__ import annotations

import streamlit as st

from ui import backend, charts, state
from ui.style import COLORS, MUTED, comment, headline, money, pct, show_df


def render() -> None:
    inp = state.current_inputs()
    f = backend.call("strategy_facts", inp)
    rec = backend.static("strategy_record")

    st.title("Our strategy")
    comment("**This sleeve is ours.** We disclose it, size it by a fixed risk budget (never by how good its "
            "backtest looks), charge one flat fee with no performance fee, report it separately every month — and "
            "you can set it to 0% at any time (sidebar).", label="Conflict of interest — disclosed", kind="disclosure")
    need = f["required_sharpe"][0.35]
    if need == need:  # not NaN
        headline(f"Tested out of sample and in four other markets, and sized with care: "
                 f"**{inp.strategy_risk_share:.0%} of the risk**, which needs a Sharpe ratio of just **{need:.2f}** "
                 f"to be worth it.")
    else:
        headline("Tested out of sample and in four other markets — with the current settings you have "
                 "**switched it off**.")
    if inp.strategy_risk_share == 0:
        st.info("You have switched the strategy off in the sidebar. The facts below are shown for reference.")

    st.subheader("What it is")
    comment("It trades S&P 500 and Treasury futures around each **month-end**, when pension and balanced funds "
            "rebalance and bond indices extend their duration — flows that move prices in predictable directions "
            "(documented by Hartley & Schwarz 2019, Etula et al. 2020, Harvey, Mazzoleni & Melone 2025). "
            "It is in the market 43% of days; the rest of the time the money sits in T-bills.\n\n"
            "Its rules come from the standard windows in the literature. **Nothing was optimised**, and the rules "
            "were frozen before a **sealed test starting January 2023**. We publish its daily returns, not its rules.",
            label="In plain words")

    # --- Record ------------------------------------------------------------------------------
    st.subheader("Its record")
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.sharpe_ranges(rec, "Return per unit of risk, with its uncertainty"),
                        width="stretch")
    with c2:
        comment(f"In its **sealed test** — {f['sealed_years']:.1f} years with the rules frozen beforehand — it earned a "
                f"Sharpe ratio of **{f['sealed_sharpe']:.2f}**. Resampling those years (block bootstrap) gives a 95% "
                f"range of **{f['sealed_boot_lo']:.2f} to {f['sealed_boot_hi']:.2f}**, and "
                f"{pct(f['sealed_prob_above_zero'], 1)} of the resamples are above zero. The wider range in the chart "
                f"(Lo 2002) is the textbook formula, which assumes normal returns.\n\n"
                "Before 2023 the record is the strategy's **development period**.")
    show_df(rec, hide_index=True, width="stretch", column_config={
        "period": "Period", "evidence": "Evidence",
        "return": st.column_config.NumberColumn("Return a year over T-bills", format="percent"),
        "volatility": st.column_config.NumberColumn("Volatility", format="percent"),
        "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
        "sharpe_lo": st.column_config.NumberColumn("95% range: low", format="%.2f"),
        "sharpe_hi": st.column_config.NumberColumn("95% range: high", format="%.2f"),
        "worst_fall": st.column_config.NumberColumn("Worst fall", format="percent"),
    })
    st.caption("Before our fee, after trading costs. 95% range: Lo (2002).")

    # --- The same rules elsewhere ---------------------------------------------------------------
    st.subheader("The same rules in other markets")
    markets = {"United States, sealed test": f["sealed_sharpe"], **f["other_markets"]}
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.hbar(list(markets), list(markets.values()),
                                    [COLORS["Month-end strategy"]] * len(markets),
                                    "Sharpe ratio with the same frozen rules", fmt="{:.2f}", xfmt=".1f", height=260),
                        width="stretch")
    with c2:
        comment(f"Run **unchanged** in four other countries, the rules earned a positive Sharpe ratio in every one "
                f"({min(f['other_markets'].values()):.2f} to {max(f['other_markets'].values()):.2f}).\n\n"
                f"And the record is not the product of trying many versions: the **deflated Sharpe ratio**, which "
                f"allows for every variant ever tested, is **{f['deflated_sharpe']:.3f}**. The 54 neighbouring "
                f"variants of the rule all behave alike, and the one we use never lost out of sample.",
                label="Evidence beyond the sealed test")

    # --- Required belief -------------------------------------------------------------------------
    st.subheader("How much do you need to believe?")
    req = f["required_sharpe"]
    labels = [f"Needed if the mandate earns Sharpe {k:.2f}" for k in req] + ["Sealed test, lower end",
                                                                               "Sealed test, measured"]
    vals = [v if v == v else 0.0 for v in req.values()] + [f["sealed_lo"], f["sealed_sharpe"]]
    colors = [COLORS["money"]] * len(req) + [MUTED, COLORS["Month-end strategy"]]
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.hbar(labels, vals, colors, "Sharpe the strategy needs to deserve its share",
                                    fmt="{:.2f}", xfmt=".1f", height=300), width="stretch")
    with c2:
        comment(f"We ran Black–Litterman backwards: for today's weights to be the best possible mix, the strategy "
                f"needs a Sharpe of only **{req[0.35]:.2f}** (if the mandate as a whole earns 0.35). Its sealed test "
                f"showed {f['sealed_sharpe']:.2f}.\n\n**The size does not depend on believing the backtest.** "
                f"We keep it at this size while its live record builds up.")

    # --- Edge counted -------------------------------------------------------------------------
    st.subheader("How much of its edge we count in the forecasts")
    m = st.columns(3)
    m[0].metric("What the statistics support", pct(f["trust"], 0),
                help="Black–Litterman weight on the sealed test, given its short length.")
    m[1].metric("What you have set (sidebar)", pct(inp.edge_kept, 0))
    m[2].metric("Edge counted a year", pct(f["edge_counted"], 1),
                help=f"{pct(inp.edge_kept, 0)} × the sealed test's {pct(f['sealed_return'])} a year over T-bills.")
    comment("We treat the sealed test as a view whose uncertainty is its own standard error. The statistics then "
            f"give it about **{pct(f['trust'], 0)}** weight, so by default we count {pct(f['trust'], 0)} of its "
            f"{pct(f['sealed_return'])} a year. Move the sidebar slider to 0% to see the mandate with no edge at all "
            "(page *What to expect*).")

    # --- Independence, capacity, weaknesses ------------------------------------------------------
    st.subheader("Does it move with the markets?")
    m = st.columns(3)
    for col, (s, c) in zip(m, f["correlations"].items()):
        col.metric(f"Correlation with {s.lower()}", f"{c:+.2f}")
    comment("Close to zero against all three: it adds a return source the other sleeves do not already give. "
            "In our forecasts it is drawn **independently of market crises**, so its past crisis gains cannot "
            "help the forecasts.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Capacity")
        st.plotly_chart(charts.hbar(["Our position", "Capacity with futures", "Capacity with ETFs only"],
                                    [f["position_m"], f["capacity_m"], f["capacity_etf_m"]],
                                    [COLORS["Month-end strategy"], COLORS["money"], MUTED],
                                    "How much the strategy can absorb ($M)", fmt="${:.0f}M", xfmt=",.0f",
                                    height=230), width="stretch")
        st.caption(f"Our position: {money(f['position_m'], 0)}. That is why the mandate uses futures, not ETFs.")
    with c2:
        st.subheader("What we keep an eye on")
        comment(f"• **The live record is still short** ({f['sealed_years']:.1f} years), so we count only part of its "
                "edge in the forecasts.\n"
                "• **Before 2023 is the development period:** one condition on the Treasury leg was set after looking "
                "at 2020–25 data, so only 2023 onwards is a clean test.\n"
                "• **Since 2020 the effect has been weaker outside the US**, and the Treasury short leg has lost money "
                "since US settlement moved to T+1 (2024).",
                label="Monitored every month")
        with st.expander("Full research notes"):
            st.markdown("- Before 2000 there was no month-end effect in equities (1970–99 Sharpe 0.34).\n"
                        f"- The probability of backtest overfitting is {f['overfit_probability']:.2f}: the 54 "
                        "neighbouring window variants are interchangeable, so which one ranks first is noise — the "
                        "chosen rule never lost out of sample.")

    st.subheader("Safeguards")
    comment(f"• **Review rule:** if its last 12 months fall below T-bills {pct(f['review_threshold'], 1)}, it goes to "
            "zero pending review.\n• **Fixed risk budget**, below your 15% cap.\n• **Flat fee**, no performance "
            "fee: we gain nothing by taking more risk.\n• **Reported separately** every month.",
            label="What protects you")
