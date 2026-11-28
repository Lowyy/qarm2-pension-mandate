"""A compact interface to the model with the default settings and two design knobs (config.Inputs).

app_api.py uses its guideline tables. Every function takes one `Inputs` and returns pandas objects or small dicts.
Results are cached, so calling a function twice costs nothing.

    from pension_mandate import api
    api.proof(api.DEFAULT)["expected"]
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import backtest, funding as fd, mandate as md, optimizer, simulation as sim, strategy as stg, stress as st
from . import expected_returns as er
from .config import (ASSUMPTIONS, CASE_LABELS, CASES, CFG, CLIENT, DEFAULT, LABELS, MANDATE, MARKET, RFP, SLEEVE_INFO,
                     SLEEVES, STRATEGY, Inputs)
from .data import excess_returns, total_returns
from .risk_model import correlation, covariance

FUND = float(CLIENT["assets"])
MANDATE_SIZE = float(CLIENT["mandate_size"])
MANDATE_SHARE = MANDATE_SIZE / FUND
RF = sim.RF
EDGE_LEVELS = (0.0, 0.2, 0.5)
OBJECTIVE = float(RFP["objective_over_tbills"])

__all__ = ["DEFAULT", "Inputs", "SLEEVES", "LABELS", "SLEEVE_INFO", "CASES", "CASE_LABELS", "CLIENT", "RFP",
           "MANDATE", "STRATEGY", "ASSUMPTIONS"]


def data_period() -> tuple[pd.Timestamp, pd.Timestamp]:
    idx = excess_returns().index
    return idx[0], idx[-1]


def sigma_today() -> pd.DataFrame:
    return covariance()[0]


def shrinkage_today() -> float:
    return covariance()[1]


# ----------------------------------------------------------------------------------- the mandate today
@lru_cache(maxsize=64)
def portfolio(vol_target: float, strategy_risk: float) -> md.MandatePortfolio:
    budgets = Inputs(vol_target=vol_target, strategy_risk=strategy_risk).budgets()
    return md.build(sigma_today(), budgets, vol_target)


def mandate_today(inp: Inputs) -> md.MandatePortfolio:
    return portfolio(inp.vol_target, inp.strategy_risk)


def holdings_table(inp: Inputs) -> pd.DataFrame:
    p = mandate_today(inp)
    rows = [{"Sleeve": LABELS[s], "Exposure (share of NAV)": p.weights[s], "Amount": p.weights[s] * MANDATE_SIZE,
             "Share of the mandate's risk": p.risk_shares[s], "How it is held": SLEEVE_INFO.loc[s, "instrument"]}
            for s in SLEEVES]
    rows.append({"Sleeve": "T-bills (collateral)", "Exposure (share of NAV)": 1.0, "Amount": MANDATE_SIZE,
                 "Share of the mandate's risk": 0.0, "How it is held": "the whole NAV sits in T-bills; futures add exposure"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- expected returns (3 cases)
@lru_cache(maxsize=64)
def means(inp: Inputs) -> pd.Series:
    return er.case_means(inp.case, sigma_today(), inp.market_sharpe, inp.equal_sharpe, inp.edge_kept)


def case_table(inp: Inputs) -> pd.DataFrame:
    """Expected return over T-bills of each sleeve under each case (with the user's edge and Sharpe settings)."""
    out = {CASES[c]["label"]: means(inp.with_(case=c)) for c in CASES}
    return pd.DataFrame(out).rename(index=LABELS)


def expected_return(inp: Inputs) -> float:
    p = mandate_today(inp)
    return float(p.weights @ means(inp)) - sim.running_cost(p.leverage)


def expected_buildup(inp: Inputs) -> pd.DataFrame:
    """weight × expected return = contribution, sleeve by sleeve, then the costs."""
    p, mu = mandate_today(inp), means(inp)
    rows = [{"Item": LABELS[s], "Exposure": p.weights[s], "Expected return over T-bills": mu[s],
             "Contribution": p.weights[s] * mu[s]} for s in SLEEVES]
    rows.append({"Item": "Fee (flat)", "Exposure": None, "Expected return over T-bills": None, "Contribution": -MANDATE["fee"]})
    rows.append({"Item": "Financing above 100% exposure", "Exposure": None, "Expected return over T-bills": None,
                 "Contribution": -MANDATE["borrow_spread"] * max(p.leverage - 1, 0)})
    rows.append({"Item": "Expected return over T-bills", "Exposure": None, "Expected return over T-bills": None,
                 "Contribution": expected_return(inp)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- the simulation (proof)
@lru_cache(maxsize=8)
def _paths(case: str, market_sharpe: float, equal_sharpe: float, edge_kept: float) -> np.ndarray:
    mu = er.case_means(case, sigma_today(), market_sharpe, equal_sharpe, edge_kept)
    return sim.sleeve_paths(mu, joint=(case == "history"))


def paths(inp: Inputs) -> np.ndarray:
    return _paths(inp.case, inp.market_sharpe, inp.equal_sharpe, inp.edge_kept)


@lru_cache(maxsize=64)
def proof(inp: Inputs) -> dict:
    p = mandate_today(inp)
    x = paths(inp)
    mandate = sim.mandate_excess(x, p.weights, p.leverage)
    o_m, o_b = sim.outcomes(mandate), sim.outcomes(x[:, :, SLEEVES.index("BONDS")])
    return {"expected": expected_return(inp), "summary": sim.summary(mandate),
            "p_beats_bonds": float(np.mean(o_m["five_year"] > o_b["five_year"])),
            "median_lead_over_bonds": float(np.median(o_m["five_year"] - o_b["five_year"])),
            "five_year_mandate": o_m["five_year"], "five_year_bonds": o_b["five_year"],
            "bonds_expected": float(means(inp)["BONDS"])}


@lru_cache(maxsize=16)
def overview(inp: Inputs) -> pd.DataFrame:
    """The same mandate under every case (and three levels of the strategy's edge)."""
    rows = {}
    for case in CASES:
        for edge in (EDGE_LEVELS if case != "history" else (None,)):
            alt = inp.with_(case=case, edge_kept=inp.edge_kept if edge is None else edge)
            r = proof(alt)
            label = f"{CASES[case]['label']} · strategy edge kept {edge:.0%}" if edge is not None else \
                f"{CASES[case]['label']} · all sleeves at 2002–26 averages"
            s = r["summary"]
            rows[label] = {"Expected over T-bills": r["expected"], "Median 5-yr": s["median 5-yr return over T-bills"],
                           f"P(5 yrs ≥ T-bills + {OBJECTIVE:.0%})": s["P(5 yrs ≥ objective)"],
                           "P(beats bonds over 5 yrs)": r["p_beats_bonds"],
                           "P(5 yrs below T-bills)": s["P(5 yrs below T-bills)"],
                           "1-yr CVaR 95%": s["1-yr CVaR 95%"],
                           "Worst fall in 5 yrs (1 in 20)": s["worst fall in 5 yrs (1 in 20)"]}
    return pd.DataFrame(rows).T


@lru_cache(maxsize=16)
def whole_fund(inp: Inputs) -> pd.DataFrame:
    """What to do with the $200M: keep the equities, buy bonds, hold cash, or hire our mandate."""
    p, mu, Sigma = mandate_today(inp), means(inp), sigma_today()
    x = paths(inp)
    eq, bd = x[:, :, 0], x[:, :, 1]
    m = sim.mandate_excess(x, p.weights, p.leverage)
    rest_eq, rest_bd = CLIENT["after_mix"]["EQUITIES"], CLIENT["after_mix"]["BONDS"]
    base = pd.Series({"EQUITIES": rest_eq, "BONDS": rest_bd, "GOLD": 0.0, "STRATEGY": 0.0})
    cases = {
        "Keep the equities (today's 60/40)": (pd.Series({"EQUITIES": 0.6, "BONDS": 0.4, "GOLD": 0.0, "STRATEGY": 0.0}),
                                              0.6 * eq + 0.4 * bd, 0.0),
        "Sell them, buy bonds": (base + pd.Series({"BONDS": MANDATE_SHARE}).reindex(SLEEVES).fillna(0.0),
                                 rest_eq * eq + (rest_bd + MANDATE_SHARE) * bd, 0.0),
        "Sell them, hold cash": (base, rest_eq * eq + rest_bd * bd, 0.0),
        "Sell them, hire our mandate": (base + MANDATE_SHARE * p.weights, rest_eq * eq + rest_bd * bd + MANDATE_SHARE * m,
                                        MANDATE_SHARE * sim.running_cost(p.leverage)),
    }
    rows = {}
    for name, (w, path, cost) in cases.items():
        w = w.reindex(SLEEVES)
        S = Sigma.values
        var = float(w.values @ S @ w.values)
        s = sim.summary(path)
        rows[name] = {"Expected over T-bills": float(w @ mu) - cost, "Volatility": float(np.sqrt(var)),
                      "Equities' share of the fund's risk": float(w["EQUITIES"] * (S @ w.values)[0] / var),
                      "1-yr CVaR 95%": s["1-yr CVaR 95%"], "Worst fall in 5 yrs (1 in 20)": s["worst fall in 5 yrs (1 in 20)"]}
    t = pd.DataFrame(rows).T
    t.insert(1, "$M a year vs buying bonds", (t["Expected over T-bills"] - t.loc["Sell them, buy bonds", "Expected over T-bills"]) * FUND / 1e6)
    return t


# ----------------------------------------------------------------------------------- the client's objective
def funding(inp: Inputs) -> dict:
    required = fd.required_return(inp.discount_rate, inp.horizon_years)
    mu = means(inp)
    rest = CLIENT["after_mix"]["EQUITIES"] * mu["EQUITIES"] + CLIENT["after_mix"]["BONDS"] * mu["BONDS"]
    return {"funded_ratio": fd.funded_ratio(), "deficit": CLIENT["liabilities"] - CLIENT["assets"],
            "required": required, "required_over_tbills": required - RF, "rest_of_fund": rest,
            "covered": rest >= required - RF, "bonds_expected": float(mu["BONDS"]), "objective": OBJECTIVE,
            "objective_vs_bonds_usd": (OBJECTIVE - float(mu["BONDS"])) * MANDATE_SIZE,
            "table": fd.required_table(), "tbill": RF}


def equity_risk_share_today() -> float:
    S = sigma_today().values
    w = np.array([CLIENT["current_mix"]["EQUITIES"], CLIENT["current_mix"]["BONDS"], 0.0, 0.0])
    return float(w[0] * (S @ w)[0] / (w @ S @ w))


def current_fund_risk(inp: Inputs) -> pd.DataFrame:
    """Today's 60/40: share of money vs share of risk."""
    S = sigma_today().values
    w = np.array([CLIENT["current_mix"]["EQUITIES"], CLIENT["current_mix"]["BONDS"], 0.0, 0.0])
    shares = w * (S @ w) / (w @ S @ w)
    return pd.DataFrame({"Share of money": w[:2], "Share of risk": shares[:2]}, index=["EQUITIES", "BONDS"])


# ----------------------------------------------------------------------------------- safety, compliance, history
@lru_cache(maxsize=16)
def stress_results(vol_target: float, strategy_risk: float) -> dict:
    p = portfolio(vol_target, strategy_risk)
    return {"replays": st.replays(p), **st.hypothetical(p)}


def stress(inp: Inputs) -> dict:
    return stress_results(inp.vol_target, inp.strategy_risk)


def compliance(inp: Inputs) -> pd.DataFrame:
    rep = stress(inp)["replays"]["Our mandate, worst point"]          # peak-to-trough, as the CIO would see it
    losses = {k: float(rep[k]) for k in ("Global financial crisis", "2022 rates shock")}
    cvar = proof(inp.with_(case="neutral"))["summary"]["1-yr CVaR 95%"]  # the harshest case, whatever is selected
    out = md.compliance(mandate_today(inp), MANDATE_SIZE, cvar, losses)
    out["Status"] = out.pop("Passed").map({True: "✓ within limit", False: "✕ breach"})
    return out


def rules(inp: Inputs) -> md.Rules:
    """The mandate's rules for the two design settings of this app (everything else at its default)."""
    return md.Rules(vol_target=inp.vol_target, budgets=tuple(inp.budgets()[SLEEVES]))


def history(inp: Inputs) -> dict:
    return backtest.history(rules(inp))


def reconciliation(inp: Inputs) -> dict:
    """Why the history-repeats case expects so much more than the neutral case, sleeve by sleeve."""
    p = mandate_today(inp)
    hist = er.historical().reindex(SLEEVES)
    neutral = means(inp.with_(case="neutral"))
    cost = sim.running_cost(p.leverage)
    t = pd.DataFrame({"Exposure": p.weights, "Earned on average 2002–26": hist, "Assumed in the neutral case": neutral,
                      "Gap in the mandate's return": p.weights * (hist - neutral)}).rename(index=LABELS)
    walk = history(inp)["tables"]["Whole period"].loc["Our mandate"]
    gold = total_returns()["GOLD"]
    return {"table": t, "history_expected": float(p.weights @ hist) - cost,
            "neutral_expected": float(p.weights @ neutral) - cost,
            "walk_forward_realised": float(walk["over T-bills per year"]), "walk_forward_sharpe": float(walk["Sharpe"]),
            "gold_multiple": float((1 + gold).prod())}


# ----------------------------------------------------------------------------------- the strategy
def strategy_dd() -> dict:
    return stg.due_diligence()


def required_belief(inp: Inputs) -> dict:
    p = mandate_today(inp)
    return {s: er.required_strategy_sharpe(p.weights, sigma_today(), s) for s in (0.2, 0.35, 0.5)}


def statistical_trust() -> float:
    return er.statistical_trust(sigma_today())


def sealed_test_edge() -> float:
    return er.sealed_test_edge()


@lru_cache(maxsize=16)
def mvo_comparison(inp: Inputs) -> pd.DataFrame:
    cols = {}
    for case in CASES:
        mu = means(inp.with_(case=case))
        cols[f"Optimizer, {CASES[case]['label'].lower()} case"] = optimizer.best_return_weights(mu, sigma_today(), inp.vol_target)
    cols["Our risk budgets (any case)"] = mandate_today(inp).weights
    return pd.DataFrame(cols).rename(index=LABELS)


# ----------------------------------------------------------------------------------- the brief (guidelines)
def guidelines() -> dict:
    """The investment guidelines the CIO signs, as tables (all numbers from the config)."""
    r, m = RFP, MANDATE
    obj = r["objective_over_tbills"]
    vol = r["vol_target"]
    objective = pd.DataFrame([
        ("Return objective", f"T-bills + {obj:.0%} a year, net of fees, over rolling {r['objective_years']} years",
         "Derived from the plan's funding arithmetic (step 3 above), not from industry habit"),
        ("Minimum standard", "Beat the bond alternative over rolling 5 years",
         "Bonds are what the board would otherwise buy with this money"),
        ("Not the objective", "T-bills + 3% or more",
         f"Would need a Sharpe ratio of {0.03 / vol:.2f} at {vol:.0%} volatility; the plan's funding does not require it"),
    ], columns=["Item", "Value", "Why"])
    limits = pd.DataFrame([
        ("Volatility", f"target {vol:.0%}, allowed {r['vol_range'][0]:.0%}–{r['vol_range'][1]:.0%}",
         "Must not become another equity-like allocation"),
        ("Equity beta", f"≤ {r['beta_limit']:.2f} (we operate ≤ {m['beta_cap']:.2f})", "The board has just sold equities"),
        ("Largest sleeve", f"≤ {r['max_sleeve_risk']:.0%} of the mandate's risk", "No hidden concentration"),
        ("Month-end strategy", f"≤ {r['max_strategy_risk']:.0%} of the risk, position ≤ capacity",
         "The newest, least-proven return source"),
        ("Leverage", f"gross exposure ≤ {r['max_gross']:.0f}× NAV (we operate ≤ {m['max_leverage']:.2f}×)",
         "Calm periods understate risk; no margin spirals"),
        ("Interest-rate duration", f"≤ {r['max_duration']:.0f} years, reported monthly to the LDI manager",
         "Must not interfere with the liability hedge"),
        ("Tail risk", f"1-year CVaR 95% ≤ {r['cvar_limit']:.0%} (simulated, re-checked quarterly)",
         "A tail budget instead of an impossible 'never lose' promise"),
        ("Crisis replays", f"peak-to-trough loss ≤ {r['stress_limit']:.0%} in 2008 and 2022, today's weights",
         "The two crises the board remembers"),
        ("Currency", f"unhedged foreign currency ≤ {r['max_fx']:.0%} of NAV", "A US-dollar plan"),
        ("Fee", f"≤ {r['fee_limit']:.2%} a year", "Every basis point is the members' money"),
    ], columns=["Limit", "Value", "Why"])
    operations = pd.DataFrame([
        ("Liquidity", r["liquidity"], "The CIO can rebalance or withdraw at any time"),
        ("Instruments", r["instruments"], "No counterparty risk, simple to audit"),
        ("Collateral", f"Unencumbered T-bills ≥ {r['collateral_multiple']:.0f}× initial margin",
         "The 2022 UK pension lesson: a margin call must never force a sale"),
        ("Rebalancing", "Monthly, trading only sleeves that drifted more than 2% of NAV", "Low turnover, low cost"),
        ("Reporting", "Monthly factsheet; quarterly committee meeting; annual independent model review", "Transparency"),
        ("Strategy review rule", STRATEGY["review_rule"], "Exit discipline for the newest sleeve"),
        ("Drawdown review", "A 10% fall from peak triggers a formal review — no automatic selling", "Avoid selling at the bottom"),
        ("Operational", "Two portfolio managers, independent custodian and administrator; 30 days' notice", "No key-person risk"),
    ], columns=["Item", "Rule", "Why"])
    return {"objective": objective, "limits": limits, "operations": operations}


# ----------------------------------------------------------------------------------- app helpers
def sidebar_summary(inp: Inputs) -> dict:
    r = proof(inp)
    p = mandate_today(inp)
    return {"expected": r["expected"], "p_objective": r["summary"]["P(5 yrs ≥ objective)"],
            "p_beats_bonds": r["p_beats_bonds"], "beta": p.beta, "leverage": p.leverage}


def warm_up() -> None:
    for f in (proof, overview, whole_fund, compliance, reconciliation, mvo_comparison):
        f(DEFAULT)
    strategy_dd()


def correlation_today() -> pd.DataFrame:
    return correlation(sigma_today()).rename(index=LABELS, columns=LABELS)
