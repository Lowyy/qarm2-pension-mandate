"""The interface the web app calls (app/ui/backend.py imports this module and nothing else from the model).

The app sends one `Inputs` — every setting a viewer can change — and gets back plain tables and numbers. This module
only translates: every number comes from the model modules (risk_model, mandate, expected_returns, simulation,
backtest, stress, funding, strategy, optimizer).

Units: returns are decimals over T-bills, a year (0.0178 = 1.78%); money is in millions of dollars (the `_m` suffix).
Sleeves are called by their display names ("Equities", "Bonds", "Gold", "Month-end strategy").
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import backtest as bt
from . import expected_returns as er
from . import funding as fd
from . import mandate as md
from . import optimizer, stress
from . import simulation as sim
from . import strategy as stg
from .api import guidelines as guideline_tables
from .config import ASSUMPTIONS, CLIENT, LABELS, MANDATE, MARKET, RFP, SIMULATION, SLEEVE_INFO, STRATEGY
from .config import SLEEVES as KEYS                     # model keys: EQUITIES, BONDS, GOLD, STRATEGY
from .risk_model import covariance

SLEEVES = [LABELS[k] for k in KEYS]                       # display names, same order as KEYS
CASES = {"neutral": "Neutral (fair pricing)", "risk_parity": "Risk parity's premise", "history": "History repeats"}
OBJECTIVE = float(RFP["objective_over_tbills"])
DAYS_PER_YEAR = 252
BONDS = KEYS.index("BONDS")
CHOICES = ["Keep the equities (today)", "Sell them, buy bonds", "Sell them, hold cash", "Sell them, hire our mandate"]


# =============================================================================================== the inputs
@dataclass(frozen=True)
class Inputs:
    """Every setting the app can change. Defaults = our proposal (all from config/defaults.yaml)."""
    # --- the plan's facts
    assets_m: float = CLIENT["assets"] / 1e6
    liabilities_m: float = CLIENT["liabilities"] / 1e6
    pensions_paid_m: float = CLIENT["benefits_paid"] / 1e6
    contributions_m: float = CLIENT["contributions"] / 1e6
    new_benefits_m: float = CLIENT["new_benefits"] / 1e6
    discount_rate: float = float(CLIENT["discount_rate"])
    horizon_years: int = int(CLIENT["horizon_years"])
    tbill_rate: float = sim.RF                            # today's 3-month T-bill rate, from the data
    mandate_size_m: float = CLIENT["mandate_size"] / 1e6
    equity_share_today: float = float(CLIENT["current_mix"]["EQUITIES"])
    stress_tolerance: float = float(RFP["stress_limit"])
    # --- the four main choices (sidebar)
    case: str = "neutral"
    edge_kept: float = float(ASSUMPTIONS["edge_kept"])
    strategy_risk_share: float = float(MANDATE["risk_budgets"]["STRATEGY"])
    vol_target: float = float(MANDATE["vol_target"])
    # --- the mandate's rules (relative risk weights of the three market sleeves: 1/1/1 = equal)
    budget_equities: float = 1.0
    budget_bonds: float = 1.0
    budget_gold: float = 1.0
    beta_cap: float = float(MANDATE["beta_cap"])
    exposure_cap: float = float(MANDATE["max_leverage"])
    # --- costs
    fee: float = float(MANDATE["fee"])
    financing_spread: float = float(MANDATE["borrow_spread"])
    trading_cost_bp: float = round(MANDATE["trading_cost"] * 1e4, 6)
    # --- market assumptions
    market_sharpe: float = float(ASSUMPTIONS["market_sharpe"])
    rp_sharpe: float = float(ASSUMPTIONS["equal_sharpe"])
    tau: float = float(ASSUMPTIONS["tau"])
    mv_equities_tn: float = float(ASSUMPTIONS["market_values_tn"]["EQUITIES"])
    mv_bonds_tn: float = float(ASSUMPTIONS["market_values_tn"]["BONDS"])
    mv_gold_tn: float = float(ASSUMPTIONS["market_values_tn"]["GOLD"])
    # --- risk model and simulation
    cov_window_years: int = int(MANDATE["cov_window_days"]) // DAYS_PER_YEAR
    n_paths: int = int(SIMULATION["paths"])
    block_mean_months: float = float(SIMULATION["mean_block_months"])
    seed: int = int(SIMULATION["seed"])


def default_inputs() -> Inputs:
    return Inputs()


# =============================================================================================== small helpers
def _rules(inp: Inputs) -> md.Rules:
    """The three market sleeves share what our strategy does not use, in the relative weights chosen."""
    relative = np.array([inp.budget_equities, inp.budget_bonds, inp.budget_gold], dtype=float)
    market = relative / relative.sum() * (1 - inp.strategy_risk_share)
    return md.Rules(vol_target=float(inp.vol_target), budgets=(*map(float, market), float(inp.strategy_risk_share)),
                    max_leverage=float(inp.exposure_cap), beta_cap=float(inp.beta_cap),
                    window_days=int(inp.cov_window_years) * DAYS_PER_YEAR)


def _costs(inp: Inputs) -> md.Costs:
    return md.Costs(fee=float(inp.fee), spread=float(inp.financing_spread), trading=float(inp.trading_cost_bp) / 1e4)


def _sigma(inp: Inputs) -> pd.DataFrame:
    """Today's covariance (Ledoit–Wolf) with the chosen risk-model window."""
    return covariance(window_days=int(inp.cov_window_years) * DAYS_PER_YEAR)[0]


def _market_values(inp: Inputs) -> tuple:
    return (float(inp.mv_equities_tn), float(inp.mv_bonds_tn), float(inp.mv_gold_tn))


def _plan(inp: Inputs) -> dict:
    """The plan's facts in the form funding.py expects ($M)."""
    return {"assets": inp.assets_m, "liabilities": inp.liabilities_m, "contributions": inp.contributions_m,
            "benefits_paid": inp.pensions_paid_m, "new_benefits": inp.new_benefits_m}


def _names(x: pd.Series | pd.DataFrame):
    """Model keys -> display names on the index."""
    return x.rename(index=LABELS)


@lru_cache(maxsize=64)
def _build(rules: md.Rules) -> md.MandatePortfolio:
    return md.build_with(covariance(window_days=rules.window_days)[0], rules)


def _mandate(inp: Inputs) -> md.MandatePortfolio:
    """Today's mandate: risk budgets on today's covariance, sized by the tightest of the three rules."""
    return _build(_rules(inp))


def _means(inp: Inputs, case: str | None = None) -> pd.Series:
    """Expected return over T-bills of each sleeve (model keys) under one case."""
    return er.case_means(case or inp.case, _sigma(inp), inp.market_sharpe, inp.rp_sharpe, inp.edge_kept,
                         dict(zip(MARKET, _market_values(inp))))


def _expected(inp: Inputs, case: str | None = None) -> float:
    """The mandate's expected return over T-bills: exposures × expected returns − fee − financing."""
    p = _mandate(inp)
    return float(p.weights @ _means(inp, case)) - _costs(inp).running(p.leverage)


# =============================================================================================== simulated futures
@lru_cache(maxsize=8)
def _sleeve_paths(case: str, market_sharpe: float, rp_sharpe: float, edge_kept: float, market_values: tuple,
                  window_days: int, n_paths: int, mean_block: float, seed: int) -> np.ndarray:
    """(paths, 60 months, 4 sleeves) of monthly returns over T-bills: history's months, the case's averages."""
    Sigma = covariance(window_days=window_days)[0]
    mu = er.case_means(case, Sigma, market_sharpe, rp_sharpe, edge_kept, dict(zip(MARKET, market_values)))
    return sim.sleeve_paths(mu, joint=(case == "history"), n_paths=n_paths, mean_block=mean_block, seed=seed)


def _paths(inp: Inputs, case: str) -> np.ndarray:
    edge = 0.0 if case == "history" else inp.edge_kept        # the history case does not use the edge setting
    return _sleeve_paths(case, inp.market_sharpe, inp.rp_sharpe, edge, _market_values(inp),
                         int(inp.cov_window_years) * DAYS_PER_YEAR, int(inp.n_paths), float(inp.block_mean_months),
                         int(inp.seed))


def _mandate_excess(inp: Inputs, case: str) -> np.ndarray:
    """(paths, 60) monthly returns over T-bills of the mandate, after its fee and financing."""
    p, c = _mandate(inp), _costs(inp)
    return sim.mandate_excess(_paths(inp, case), p.weights, p.leverage, c.fee, c.spread)


@lru_cache(maxsize=32)
def _summary(inp: Inputs, case: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """The key odds of one case, plus the 5-year results of the mandate and of bonds (one value per future)."""
    rf = inp.tbill_rate
    mandate = _mandate_excess(inp, case)
    ours = sim.outcomes(mandate, rf)["five_year"]
    bonds = sim.outcomes(_paths(inp, case)[:, :, BONDS], rf)["five_year"]
    s = sim.summary(mandate, rf, OBJECTIVE)
    summary = {
        "case": case, "expected": _expected(inp, case),
        "median_5y": s["median 5-yr return over T-bills"],
        "p5_5y": s["5-yr return, bad case (5th pct)"], "p95_5y": s["5-yr return, good case (95th pct)"],
        "p_objective": s["P(5 yrs ≥ objective)"], "p_beat_bonds": float(np.mean(ours > bonds)),
        "p_below_tbills": s["P(5 yrs below T-bills)"], "median_lead_over_bonds": float(np.median(ours - bonds)),
        "var95_1y": s["1-yr VaR 95%"], "cvar95_1y": s["1-yr CVaR 95%"], "cvar99_1y": s["1-yr CVaR 99%"],
        "worst_fall_1in20": s["worst fall in 5 yrs (1 in 20)"], "median_worst_fall": s["worst fall in 5 yrs (median)"],
        "p_fall_over_20": s["P(fall > 20% within 5 yrs)"],
    }
    return summary, ours, bonds


def simulate(inp: Inputs, case: str | None = None) -> dict:
    """The odds under one case, the $M fan of the mandate over 5 years, and every future's 5-year result."""
    case = case or inp.case
    summary, ours, bonds = _summary(inp, case)
    rf, size = inp.tbill_rate, inp.mandate_size_m
    value = size * sim.wealth(_mandate_excess(inp, case), rf)           # (paths, 61): today, then each month
    q = np.quantile(value, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
    months = np.arange(value.shape[1])
    fan = pd.DataFrame({"month": months, "p5": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4],
                        "tbills": size * (1 + rf) ** (months / 12),
                        "objective": size * (1 + rf + OBJECTIVE) ** (months / 12)})
    return {"summary": summary, "fan": fan, "outcomes_5y": ours, "bonds_outcomes_5y": bonds}


def compare_cases(inp: Inputs) -> pd.DataFrame:
    """The same mandate under the three futures, one row each (harsh → optimistic)."""
    rows = [_summary(inp, case)[0] for case in CASES]
    return pd.DataFrame(rows, index=list(CASES.values()))


def expected_returns(inp: Inputs) -> pd.DataFrame:
    """Expected return over T-bills of each sleeve (rows) under each case (columns)."""
    return pd.DataFrame({case: _means(inp, case).values for case in CASES}, index=SLEEVES)


def return_attribution(inp: Inputs, case: str | None = None) -> pd.DataFrame:
    """How the expected return adds up: each sleeve's exposure × its expected return, then the costs."""
    p, mu = _mandate(inp), _means(inp, case)
    rows = [(LABELS[k], float(p.weights[k] * mu[k])) for k in KEYS]
    rows += [("Fee", -inp.fee), ("Financing", -inp.financing_spread * max(p.leverage - 1, 0))]
    return pd.DataFrame(rows, columns=["item", "contribution"])


# =============================================================================================== the portfolio
def portfolio(inp: Inputs) -> dict:
    p = _mandate(inp)
    x = md.exposures(p, inp.mandate_size_m * 1e6)
    holdings = pd.DataFrame({
        "sleeve": SLEEVES,
        "exposure": p.weights.values,
        "amount_m": p.weights.values * inp.mandate_size_m,
        "risk_share": p.risk_shares.values,
        "sleeve_vol": np.sqrt(np.diag(_sigma(inp).loc[KEYS, KEYS].values)),
        "instrument": SLEEVE_INFO.loc[KEYS, "instrument"].values,
    })
    return {"holdings": holdings, "gross_exposure": x["gross"], "ex_ante_vol": p.volatility, "ex_ante_beta": p.beta,
            "binding": p.limited_by, "candidates": p.candidates, "duration": x["duration"], "fx_unhedged": x["fx"],
            "margin": x["margin"], "margin_cover": x["collateral_multiple"],
            "strategy_position_m": x["strategy_notional"] / 1e6, "strategy_capacity_m": STRATEGY["capacity_usd"] / 1e6,
            "financing_cost": inp.financing_spread * max(x["gross"] - 1, 0)}


def compliance(inp: Inputs) -> pd.DataFrame:
    """The 13 hard guidelines: guideline, limit, today, passed. CVaR from the neutral case (the harshest)."""
    rep = _replays(inp)[0].set_index("crisis")["mandate_worst"]
    losses = {k: float(rep[k]) for k in ("Global financial crisis", "2022 rates shock")}
    cvar = _summary(inp, "neutral")[0]["cvar95_1y"]
    table = md.compliance(_mandate(inp), inp.mandate_size_m * 1e6, cvar, losses, stress_limit=inp.stress_tolerance,
                          fee=inp.fee, rules=_rules(inp))
    return table.rename(columns=str.lower)


def guidelines() -> pd.DataFrame:
    """The guidelines the CIO signs: the hard limits plus collateral, liquidity and instruments."""
    g = guideline_tables()
    limits = g["limits"].set_axis(["rule", "limit", "why"], axis=1)
    operations = g["operations"].set_axis(["rule", "limit", "why"], axis=1)
    operations = operations[operations["rule"].isin(["Collateral", "Liquidity", "Instruments"])]
    return pd.concat([limits, operations], ignore_index=True)


def optimizer_comparison(inp: Inputs) -> pd.DataFrame:
    """What a return-maximising optimizer would hold under the same limits, for each case, next to ours."""
    out = {}
    for case, label in CASES.items():
        out[f"Optimizer · {label}"] = optimizer.best_return_weights(_means(inp, case), _sigma(inp), inp.vol_target,
                                                                     inp.beta_cap, inp.exposure_cap)
    out["Our risk budgets (any case)"] = _mandate(inp).weights
    return _names(pd.DataFrame(out))


def current_fund_risk(inp: Inputs) -> pd.DataFrame:
    """The plan's mix today: share of the money vs share of the risk (Euler risk contributions)."""
    S = _sigma(inp).loc[["EQUITIES", "BONDS"], ["EQUITIES", "BONDS"]].values
    w = np.array([inp.equity_share_today, 1 - inp.equity_share_today])
    return pd.DataFrame({"asset": ["Equities", "Bonds"], "money_share": w, "risk_share": w * (S @ w) / (w @ S @ w)})


# =============================================================================================== funding and objective
def _required(inp: Inputs) -> float:
    return fd.required_return(inp.discount_rate, inp.horizon_years, _plan(inp))


def funding(inp: Inputs) -> dict:
    plan, d = _plan(inp), inp.discount_rate
    required = _required(inp)
    expected_total = inp.tbill_rate + whole_fund_expected(inp)
    grid = pd.DataFrame({f"{rate:.1%}": [fd.required_return(rate, years, plan) for years in (7, 10, 15)]
                         for rate in (d - 0.005, d, d + 0.005)}, index=["7 years", "10 years", "15 years"])
    years = max(int(inp.horizon_years), 10)
    paths = pd.concat([fd.path(required, d, years, plan).assign(path="At the return you need"),
                       fd.path(expected_total, d, years, plan).assign(path="At the return expected (with our mandate)")],
                      ignore_index=True).rename(columns={"assets": "assets_m", "liabilities": "liabilities_m"})
    return {"funding_ratio": fd.funded_ratio(plan), "deficit_m": inp.liabilities_m - inp.assets_m,
            "required_return": required, "required_over_tbills": required - inp.tbill_rate,
            "expected_fund_return": expected_total, "paths": paths, "grid": grid}


def objective(inp: Inputs) -> dict:
    """Where the mandate's objective comes from: what the fund needs, what the rest gives, what bonds give."""
    mu = _means(inp)
    sold = inp.mandate_size_m / inp.assets_m
    rest = (inp.equity_share_today - sold) * mu["EQUITIES"] + (1 - inp.equity_share_today) * mu["BONDS"]
    required = _required(inp)
    return {"required_total": required, "required_over_tbills": required - inp.tbill_rate,
            "rest_of_fund_over_tbills": float(rest), "bonds_over_tbills": float(mu["BONDS"]),
            "objective_over_tbills": OBJECTIVE, "sharpe_for_objective": OBJECTIVE / inp.vol_target,
            "sharpe_for_3pct": 0.03 / inp.vol_target, "market_sharpe": inp.market_sharpe}


# =============================================================================================== our strategy
PERIODS = {"2002–2009 (development period)": ("2002–2009", "development"),
           "2010–2022 (development period)": ("2010–2022", "development"),
           "2023–2026 (sealed test)": ("2023–2026", "sealed test"),
           "Whole record 2002–2026": ("Whole record 2002–2026", "mixed"),
           "Equities, whole record (for comparison)": ("Equities, for comparison", "benchmark")}


def strategy_record() -> pd.DataFrame:
    """The strategy's record by period (before our fee), with the 95% range of each Sharpe ratio."""
    rows = []
    for key, r in stg.due_diligence()["table"].iterrows():
        period, evidence = PERIODS[key]
        rows.append((period, evidence, r["return over T-bills"], r["volatility"], r["Sharpe"], r["Sharpe low (95%)"],
                     r["Sharpe high (95%)"], r["worst fall"]))
    return pd.DataFrame(rows, columns=["period", "evidence", "return", "volatility", "sharpe", "sharpe_lo",
                                       "sharpe_hi", "worst_fall"])


def strategy_facts(inp: Inputs) -> dict:
    dd = stg.due_diligence()
    k = dd["kpis"]
    p, Sigma = _mandate(inp), _sigma(inp)
    switched_off = p.weights["STRATEGY"] <= 0
    required = {s: (float("nan") if switched_off else er.required_strategy_sharpe(p.weights, Sigma, s))
                for s in (0.20, 0.35, 0.50)}
    return {"sealed_sharpe": k["sharpe_sealed"], "sealed_lo": k["sealed_low"], "sealed_hi": k["sealed_high"],
            "sealed_years": k["sealed_years"], "sealed_return": er.sealed_test_edge(), "required_sharpe": required,
            "trust": er.statistical_trust(Sigma, inp.tau), "edge_counted": inp.edge_kept * er.sealed_test_edge(),
            "capacity_m": STRATEGY["capacity_usd"] / 1e6, "capacity_etf_m": STRATEGY["capacity_etf_usd"] / 1e6,
            "position_m": float(p.weights["STRATEGY"] * inp.mandate_size_m),
            "correlations": {LABELS[m]: float(dd["correlations"].loc[m, "all months"]) for m in MARKET},
            "overfit_probability": STRATEGY["overfit_probability"],
            "sealed_boot_lo": STRATEGY["sealed_bootstrap_range"][0], "sealed_boot_hi": STRATEGY["sealed_bootstrap_range"][1],
            "sealed_prob_above_zero": STRATEGY["sealed_prob_above_zero"], "deflated_sharpe": STRATEGY["deflated_sharpe"],
            "other_markets": dict(STRATEGY["other_markets_sharpe"]), "review_threshold": STRATEGY["review_threshold"]}


# =============================================================================================== history and stress
STATS = {"growth per year": "growth", "over T-bills per year": "over_tbills", "volatility": "volatility",
         "Sharpe": "sharpe", "worst fall": "worst_fall"}


def backtest(inp: Inputs) -> dict:
    """The rules applied month by month since 2003 (walk-forward, no look-ahead, after all costs)."""
    h = bt.history(_rules(inp), _costs(inp), float(inp.equity_share_today))
    tables = {name: t[list(STATS)].rename(columns=STATS) for name, t in h["tables"].items()}
    exposure = h["info"]["leverage"].copy()
    exposure.index = exposure.index.to_timestamp()
    return {"growth": h["growth"].resample("ME").last() * 100,
            "stats": tables["Whole period"],
            "by_period": {name: t.to_dict(orient="index") for name, t in tables.items() if name != "Whole period"},
            "yearly": h["calendar_years"], "exposure": exposure.rename("gross exposure"), "is_walk_forward": True}


def history_gap(inp: Inputs) -> pd.DataFrame:
    """Why 'history repeats' expects more than 'neutral': exposure × (past average − neutral assumption)."""
    p = _mandate(inp)
    past, neutral = er.historical().reindex(KEYS), _means(inp, "neutral")
    return pd.DataFrame({"sleeve": SLEEVES, "exposure": p.weights.values, "history_avg": past.values,
                         "neutral_assumed": neutral.values, "gap": (p.weights * (past - neutral)).values})


@lru_cache(maxsize=32)
def _replays_for(rules: md.Rules, equity_share: float) -> tuple[pd.DataFrame, dict]:
    p = _build(rules)
    rep = stress.replays(p, equity_share)
    table = pd.DataFrame({
        "crisis": rep.index, "start": rep["from"].values, "end": rep["to"].values,
        "mandate_worst": rep["Our mandate, worst point"].values, "mandate_end": rep["Our mandate, end"].values,
        "mandate_no_strategy_worst": rep["… if the strategy only earned T-bills, worst point"].values,
        "sixty_forty_worst": rep["60/40, worst point"].values, "bonds_worst": rep["Bonds, worst point"].values,
        "equities_worst": rep["Equities, worst point"].values,
        "strategy_evidence": rep["Strategy evidence"].replace({"development period": "development"}).values,
    })
    return table, stress.replay_paths(p, equity_share)


def _replays(inp: Inputs) -> tuple[pd.DataFrame, dict]:
    return _replays_for(_rules(inp), float(inp.equity_share_today))


def crisis_replays(inp: Inputs) -> dict:
    """Today's weights through five real crises: the table, and each portfolio's day-by-day path."""
    table, paths = _replays(inp)
    return {"table": table.copy(), "paths": paths}


def shock(inp: Inputs, equities: float, bonds: float, gold: float, strategy: float) -> dict:
    """A one-off move of each sleeve (−0.30 = −30%) -> the mandate, the plan's mix and bonds."""
    r = stress.shock(_mandate(inp), pd.Series({"EQUITIES": equities, "BONDS": bonds, "GOLD": gold,
                                               "STRATEGY": strategy}), float(inp.equity_share_today))
    return {"mandate": r["Our mandate"], "sixty_forty": r["60/40"], "bond_alternative": r["Bonds"]}


def hypothetical_shocks(inp: Inputs) -> pd.DataFrame:
    """The harsh one-off shocks of the config (our strategy takes its worst fall at the same time)."""
    rows = []
    for name, s in stress.SCENARIOS.items():
        rows.append({"shock": name, "shock_equities": s["EQUITIES"], "shock_bonds": s["BONDS"],
                     "shock_gold": s["GOLD"], "shock_strategy": s["STRATEGY"],
                     **shock(inp, s["EQUITIES"], s["BONDS"], s["GOLD"], s["STRATEGY"])})
    return pd.DataFrame(rows)


# =============================================================================================== the whole fund
def _fund_choices(inp: Inputs, case: str) -> dict:
    """The four uses of the money: {name: (fund weights per sleeve, fund monthly excess paths, yearly cost)}."""
    p, c = _mandate(inp), _costs(inp)
    x = _paths(inp, case)
    eq, bd = x[:, :, KEYS.index("EQUITIES")], x[:, :, BONDS]
    sold = inp.mandate_size_m / inp.assets_m
    e_today, b_today = inp.equity_share_today, 1 - inp.equity_share_today
    e_after = e_today - sold
    rest = pd.Series({"EQUITIES": e_after, "BONDS": b_today, "GOLD": 0.0, "STRATEGY": 0.0})
    return {
        CHOICES[0]: (pd.Series({"EQUITIES": e_today, "BONDS": b_today, "GOLD": 0.0, "STRATEGY": 0.0}),
                     e_today * eq + b_today * bd, 0.0),
        CHOICES[1]: (rest + pd.Series({"EQUITIES": 0.0, "BONDS": sold, "GOLD": 0.0, "STRATEGY": 0.0}),
                     e_after * eq + (b_today + sold) * bd, 0.0),
        CHOICES[2]: (rest, e_after * eq + b_today * bd, 0.0),
        CHOICES[3]: (rest + sold * p.weights, e_after * eq + b_today * bd + sold * _mandate_excess(inp, case),
                     sold * c.running(p.leverage)),
    }


def whole_fund_expected(inp: Inputs, case: str | None = None) -> float:
    """Expected return over T-bills of the whole fund if it hires our mandate."""
    w, _, cost = _fund_choices(inp, case or inp.case)[CHOICES[3]]
    return float(w @ _means(inp, case)) - cost


def whole_fund(inp: Inputs, case: str | None = None) -> dict:
    """The four choices for the whole fund, compared on the same simulated futures."""
    case = case or inp.case
    mu, S = _means(inp, case), _sigma(inp).loc[KEYS, KEYS].values
    rows = {}
    for name, (w, path, cost) in _fund_choices(inp, case).items():
        w = w.reindex(KEYS)
        variance = float(w.values @ S @ w.values)
        s = sim.summary(path, inp.tbill_rate, OBJECTIVE)
        rows[name] = {"expected": float(w @ mu) - cost, "volatility": np.sqrt(variance),
                      "equity_risk_share": float(w["EQUITIES"] * (S @ w.values)[0] / variance),
                      "cvar95_1y": s["1-yr CVaR 95%"], "worst_fall_1in20": s["worst fall in 5 yrs (1 in 20)"]}
    table = pd.DataFrame(rows).T
    keep, bonds, ours = table.loc[CHOICES[0]], table.loc[CHOICES[1]], table.loc[CHOICES[3]]
    table["vs_bonds_m"] = (table["expected"] - bonds["expected"]) * inp.assets_m
    return {"table": table,
            "vol_cut_kept": float((keep["volatility"] - ours["volatility"]) / (keep["volatility"] - bonds["volatility"])),
            "return_won_back": float((ours["expected"] - bonds["expected"]) / (keep["expected"] - bonds["expected"]))}
