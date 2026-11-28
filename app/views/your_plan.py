"""Page 1 · Your plan — the client's problem and where the objective comes from."""
from __future__ import annotations

import streamlit as st

from ui import backend, charts, state
from ui.style import COLORS, GLOSSARY, comment, headline, money, pct, tb, show_data, show_df


def render() -> None:
    inp = state.current_inputs()
    risk = backend.call("current_fund_risk", inp)
    fund = backend.call("funding", inp)
    obj = backend.call("objective", inp)

    st.title("Your plan")
    eq = risk.set_index("asset").loc["Equities"]
    headline(f"Your {eq.money_share:.0%}/{1 - eq.money_share:.0%} portfolio looks balanced. It isn't: "
             f"equities are **{eq.money_share:.0%} of the money but {eq.risk_share:.0%} of the risk**.")

    # --- The problem -----------------------------------------------------------------------
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.money_vs_risk(list(risk.asset), list(risk.money_share), list(risk.risk_share),
                                             "Your fund today: where the money is vs where the risk comes from"),
                        width="stretch")
    with c2:
        st.markdown("#### Why")
        vols = backend.call("portfolio", inp)["holdings"].set_index("sleeve").sleeve_vol
        comment(
            f"Equities move about **{vols['Equities'] / vols['Bonds']:.1f} times as much as bonds** "
            f"({pct(vols['Equities'])} vs {pct(vols['Bonds'])} volatility over the last {inp.cov_window_years} years). So when the stock market falls, the whole fund falls with it — whatever the bonds do.\n\n"
            f"In practice your fund is **one bet on the stock market**. That is what 2008 (equities −57%) and "
            f"2022 (stocks *and* bonds down together) showed: the funding ratio fell, and the company had to "
            f"pay in more.")
        comment(f"The board has decided to sell **{money(inp.mandate_size_m, 0)} of equities** "
                f"({inp.mandate_size_m / inp.assets_m:.0%} of the fund) and hire a manager for that money. "
                "This app shows what we would do with it.", label="The decision")

    # --- Where you stand ---------------------------------------------------------------------
    st.subheader("Where you stand today")
    m = st.columns(4)
    m[0].metric("Assets", money(inp.assets_m))
    m[1].metric("Pensions owed (today's value)", money(inp.liabilities_m))
    m[2].metric("Funding ratio", pct(fund["funding_ratio"], 0), help=GLOSSARY["funding"])
    m[3].metric("Shortfall", money(fund["deficit_m"], 0))

    with st.expander("✏️ Change your plan's facts", expanded=False):
        st.caption("Every number on this page, and the whole-fund page, updates as you change these.")
        cols = st.columns(3)
        plan_fields = [c.field for c in state.CONTROLS if c.group == "plan"]
        for i, f in enumerate(plan_fields):
            state.draw(f, cols[i % 3])
        st.button("↺ Reset the plan's facts", on_click=state.reset_group, args=(("plan",),))

    # --- What the fund needs -----------------------------------------------------------------
    st.subheader("What your whole fund needs to earn")
    st.caption("Each year, assets grow with the return, plus contributions, minus pensions paid. "
               "The pensions owed grow at the discount rate, plus new pensions earned, minus pensions paid.")
    m = st.columns(3)
    m[0].metric(f"Return needed to be fully funded in {inp.horizon_years} years",
                pct(fund["required_return"], 2) + " a year")
    m[1].metric("…which is", tb(fund["required_over_tbills"], 2), help=GLOSSARY["tbills"])
    m[2].metric("Expected for your whole fund, with our mandate", tb(fund["expected_fund_return"] - inp.tbill_rate, 2),
                delta=f"{(fund['expected_fund_return'] - fund['required_return']) * 100:+.2f} pts vs what you need",
                help=f"Under the '{backend.CASES[inp.case]}' assumption (sidebar).")

    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    paths = fund["paths"]
    with c1:
        st.plotly_chart(charts.funding_paths(paths, "Funding ratio, year by year"), width="stretch")
        show_data(paths.pivot(index="year", columns="path", values="funding_ratio"))
    with c2:
        exp_path = paths[paths.path.str.startswith("At the return expected")]
        reached = exp_path[exp_path.funding_ratio >= 1.0]
        when = (f"reaches full funding in **year {int(reached.year.iloc[0])}**" if len(reached)
                else f"does **not** reach full funding within {int(exp_path.year.max())} years")
        on_track = fund["expected_fund_return"] >= fund["required_return"]
        comment(
            f"The dashed line is the path at exactly the return you need ({pct(fund['required_return'], 2)}): "
            f"it closes the gap in year {inp.horizon_years}. "
            f"The orange line uses the return we expect for the whole fund after the sale: it {when}.\n\n"
            + ("**The return you need is already covered.** Your real problem is risk: a bad market can push the "
               "funding ratio down on the way."
               if on_track else
               "**Under these settings the expected return falls short of the need.** Risk control still matters, "
               "but the board may also need higher contributions or a longer horizon."))
        with st.expander("How the need changes with the discount rate and the horizon"):
            show_df(fund["grid"], pct_decimals=2, column_config={c: st.column_config.NumberColumn(c, format="percent") for c in fund["grid"].columns})
            st.caption("Return the whole fund needs a year (nominal).")

    # --- What the $200M must do -----------------------------------------------------------------
    st.subheader(f"So what should the {money(inp.mandate_size_m, 0)} do?")
    labels = ["Your whole fund needs", "The rest of your fund already adds",
              "Bonds (what you would buy otherwise)", "Our objective for the mandate"]
    vals = [obj["required_over_tbills"], obj["rest_of_fund_over_tbills"], obj["bonds_over_tbills"],
            obj["objective_over_tbills"]]
    colors = [COLORS["money"], COLORS["money"], COLORS["Bonds"], COLORS["Our mandate"]]
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.hbar(labels, vals, colors, "Expected return over T-bills, a year"),
                        width="stretch")
    with c2:
        covered = obj["rest_of_fund_over_tbills"] >= obj["required_over_tbills"]
        comment(
            f"Your fund needs {tb(obj['required_over_tbills'], 2)}. "
            + (f"The other {1 - inp.mandate_size_m / inp.assets_m:.0%} of the fund is expected to add "
               f"{tb(obj['rest_of_fund_over_tbills'])} on its own, so **the need is covered**. "
               if covered else
               f"The rest of the fund adds only {tb(obj['rest_of_fund_over_tbills'])}, **less than the need**. ")
            + f"So this money's job is to **cut risk without dragging return**. Its real competitor is bonds "
              f"({tb(obj['bonds_over_tbills'])} expected).\n\n"
              f"**Our objective: T-bills + 2% a year after fees, over rolling 5 years. Minimum: beat bonds.**")
        comment(
            f"At {pct(inp.vol_target, 1)} volatility, T-bills + 2% needs a Sharpe ratio of "
            f"**{obj['sharpe_for_objective']:.2f}** — about what a balanced mix of markets earns. T-bills + 3% would "
            f"need **{obj['sharpe_for_3pct']:.2f}**, more than the whole world market ({obj['market_sharpe']:.2f}): "
            "a claim of skill nobody can prove in advance, and one your funding does not need.",
            label="Why 2% and not more?")

    # --- The guidelines ---------------------------------------------------------------------------
    st.subheader("What you asked us: the guidelines you sign")
    st.caption("Every limit below is checked live on the page *Our mandate*.")
    show_df(backend.static("guidelines"), hide_index=True, width="stretch",
                 column_config={"rule": "Rule", "limit": "Limit", "why": "Why the board wants it"})
