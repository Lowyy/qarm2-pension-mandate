"""Page 2 · Our mandate — the portfolio, the size rule, the guidelines, why not an optimizer."""
from __future__ import annotations

import streamlit as st

from ui import backend, charts, state
from ui.style import COLORS, GLOSSARY, comment, headline, money, pct, show_data, show_df


def render() -> None:
    inp = state.current_inputs()
    p = backend.call("portfolio", inp)
    h = p["holdings"]
    comp = backend.call("compliance", inp)

    st.title("Our mandate")
    budgets = " / ".join(f"{v:.0%}" for v in h.risk_share)
    headline(f"Four building blocks, each causing a fixed share of the risk (**{budgets}**). "
             "No single market can sink the mandate, and the weights need **no return forecast**.")

    m = st.columns(4)
    m[0].metric("Total exposure", f"{p['gross_exposure']:.2f}×", help=GLOSSARY["exposure"])
    m[1].metric("Expected volatility", pct(p["ex_ante_vol"]), help=GLOSSARY["volatility"])
    m[2].metric("Equity beta", f"{p['ex_ante_beta']:.2f}", help=GLOSSARY["beta"])
    m[3].metric("What sets the size", p["binding"].capitalize())

    # --- Money vs risk by sleeve ----------------------------------------------------------------
    st.subheader("The four building blocks")
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.money_vs_risk(list(h.sleeve), list(h.exposure), list(h.risk_share),
                                             "Share of the money vs share of the risk"),
                        width="stretch")
    with c2:
        big = h.loc[h.exposure.idxmax()]
        vols = h.set_index("sleeve").sleeve_vol
        comment(
            f"**Equal risk needs very unequal money.** {big.sleeve} take {big.exposure:.0%} of the money but cause "
            f"only {big.risk_share:.0%} of the risk, because bonds move about a third as much as equities or gold "
            f"(volatility {pct(vols['Bonds'], 0)} vs {pct(vols['Equities'], 0)} and {pct(vols['Gold'], 0)}).\n\n"
            f"Compare with your fund today, where equities cause "
            f"{pct(backend.call('current_fund_risk', inp).set_index('asset').loc['Equities', 'risk_share'], 0)} "
            f"of the risk.")
        comment("**Equities** – the long-run return engine, kept small by your beta limit.  \n"
                "**Bonds** – usually rise when equities crash.  \n"
                "**Gold** – holds up when stocks *and* bonds fall together, as in 2022.  \n"
                "**Our month-end strategy** – the only liquid return source not driven by the other three.",
                label="Why each one is there")

    tbl = h[["sleeve", "instrument", "exposure", "amount_m", "risk_share"]].copy()
    show_df(
        tbl, hide_index=True, width="stretch",
        column_config={
            "sleeve": "Building block", "instrument": "Held with",
            "exposure": st.column_config.NumberColumn("Exposure (% of the money)", format="percent"),
            "amount_m": st.column_config.NumberColumn("Amount", format="$%.1fM"),
            "risk_share": st.column_config.ProgressColumn("Share of the risk", format="percent",
                                                          min_value=0.0, max_value=0.5),
        })
    st.caption(f"Total exposure {p['gross_exposure']:.1%} of the money ({money(p['gross_exposure'] * inp.mandate_size_m)}). "
               f"The whole {money(inp.mandate_size_m, 0)} sits in T-bills as collateral; futures provide the exposures.")

    # --- Size rule -----------------------------------------------------------------------------
    st.subheader("How big is the mandate? The size rule")
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.size_rule(p["candidates"], p["binding"],
                                         "Exposure each limit allows — the smallest one decides"),
                        width="stretch")
    with c2:
        msg = {
            "volatility target": f"Today the **volatility target ({pct(inp.vol_target)})** decides: the mandate is "
                                 f"scaled to {p['gross_exposure']:.2f}× so that it swings about "
                                 f"{pct(p['ex_ante_vol'])} a year.",
            "beta limit": f"Today the **beta limit ({inp.beta_cap:.2f})** decides. Asking for more volatility would "
                          f"change nothing: more exposure would bring back equity risk you have just sold. "
                          f"Volatility ends at {pct(p['ex_ante_vol'])} instead of the {pct(inp.vol_target)} target.",
            "exposure cap": f"Today the **exposure cap ({inp.exposure_cap:.2f}×)** decides: risk looks calm, and we "
                            "refuse to add leverage because calm periods understate risk.",
        }[p["binding"]]
        comment(msg + "\n\nThe rule is applied every month with only the data available that day.")

    # --- Compliance ---------------------------------------------------------------------------------
    st.subheader("Your guidelines, checked live")
    n_ok = int(comp.passed.sum())
    if n_ok == len(comp):
        st.success(f"**All {len(comp)} guidelines pass** with the current settings.")
    else:
        bad = ", ".join(comp.loc[~comp.passed, "guideline"])
        st.error(f"**{len(comp) - n_ok} of {len(comp)} guidelines fail** with the current settings: {bad}. "
                 "We would not run the mandate like this.")
    show = comp.assign(status=comp.passed.map({True: "✅ Pass", False: "❌ Fail"}))[
        ["status", "guideline", "limit", "today"]]
    show_df(show, hide_index=True, width="stretch",
                 column_config={"status": "", "guideline": "Guideline", "limit": "Your limit",
                                "today": "With these settings"})
    st.caption("Also in the agreement: weekly dealing, exchange-traded instruments only, monthly rebalancing "
               "(only sleeves that drift more than 2% of the money are traded).")

    # --- Optimizer comparison ------------------------------------------------------------------------
    st.subheader("Why not let an optimizer pick the weights?")
    opt = backend.call("optimizer_comparison", inp)
    c1, c2 = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with c1:
        st.plotly_chart(charts.stacked_weights(opt, "Same limits, different return assumptions"),
                        width="stretch")
        show_data(opt)
    with c2:
        oc = [c for c in opt.columns if c.lower().startswith("optimizer")]
        b_lo, b_hi = opt.loc["Bonds", oc].min(), opt.loc["Bonds", oc].max()
        s_lo, s_hi = opt.loc["Month-end strategy", oc].min(), opt.loc["Month-end strategy", oc].max()
        comment(
            f"A return-maximising optimizer, under exactly the same limits, puts between **{b_lo:.0%} and "
            f"{b_hi:.0%} in bonds** and between {s_lo:.0%} and {s_hi:.0%} in our strategy — depending only on "
            "which return forecast it is fed.\n\n"
            "Our return forecasts failed when we tested them out of sample, so weights built on them would be "
            "built on noise. **Risk budgeting gives one portfolio whatever the assumption**, and your "
            "'no sleeve above 40% of the risk' limit is itself a risk budget.")

    # --- How it is held ------------------------------------------------------------------------------
    st.subheader("How it is held")
    m = st.columns(4)
    m[0].metric("Collateral in T-bills", money(inp.mandate_size_m, 0))
    m[1].metric("Initial margin", pct(p["margin"]), help="Cash the exchanges hold against the futures.")
    m[2].metric("T-bills cover the margin", f"{p['margin_cover']:.0f}×", help="Your limit: at least 3×.")
    m[3].metric("Fee", pct(inp.fee, 2) + " flat", help="No performance fee.")
    comment(f"Duration {p['duration']:.1f} years (limit 4), reported monthly to your LDI manager. "
            f"Unhedged foreign currency {pct(p['fx_unhedged'])} of the money (limit 10%). "
            "Only exchange-traded futures and T-bills: the only counterparties are clearing houses. "
            "**A margin call never forces a sale.**", label="Liquidity and safety in practice")
