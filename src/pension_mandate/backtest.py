"""History (labelled as such; past performance is not a forecast): the mandate's rules applied month by month.

At every month-end, with only the data available that day, we rebuild the portfolio (Ledoit–Wolf covariance,
risk budgets, volatility target, beta and exposure limits) and hold it for the next month. This shows how the
RULES behave — their risk, their crisis losses, their limits — not what the future will earn.
Caveat: the strategy's 2002–22 returns are its development period, so its history before 2023 flatters it.

Two steps, cached separately:
  decisions(rules)            the weights chosen each month (slow: one covariance per month-end)
  walk_forward(rules, costs)  the daily returns of those weights after fee, financing and trading costs (fast)
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import mandate as md
from .config import CFG, CLIENT, SLEEVES
from .data import total_returns, tbill_returns
from .mandate import Costs, Rules
from .risk_model import covariance
from .stats import drawdown, growth_of_one, portfolio_stats

COLUMNS = SLEEVES + ["CASH"]
PORTFOLIOS = ["Our mandate", "60/40 (the plan today)", "Bonds (the alternative)", "Equities (what was sold)"]


def run_monthly(W: pd.DataFrame, totals: pd.DataFrame) -> pd.Series:
    """Daily returns of a portfolio set back to W's weights on the first trading day of each month.
    W: one row per month (pandas Period), columns SLEEVES + CASH, each row summing to 1 (CASH may be negative)."""
    months = totals.index.to_period("M")
    keep = months.isin(W.index)
    T, months = totals.loc[keep, COLUMNS], months[keep]
    growth = (1 + T).groupby(months).cumprod()                         # each holding's growth since the month began
    value = (growth * W.loc[months, COLUMNS].set_axis(T.index)).sum(axis=1)
    first_day = pd.Series(np.r_[True, months[1:] != months[:-1]], index=T.index)
    return value / value.shift(1).where(~first_day, 1.0) - 1


@lru_cache(maxsize=32)
def decisions(rules: Rules = Rules()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rules' choice for every month: weights (one row per month, SLEEVES + CASH) and what limited the size.
    Each decision uses only the data up to the last trading day of the month before."""
    totals = total_returns()
    month_ends = totals.index.to_series().groupby(totals.index.to_period("M")).max()
    first_decision = totals.index[0] + pd.Timedelta(days=365)          # one year of data before the first decision
    rows, info = [], []
    for month, day in month_ends.iloc[:-1].items():
        if day < first_decision:
            continue
        Sigma, _ = covariance(end=day, window_days=rules.window_days)
        p = md.build_with(Sigma, rules)
        rows.append(pd.Series({**p.weights.to_dict(), "CASH": p.cash}, name=month + 1))
        info.append({"month": month + 1, "leverage": p.leverage, "volatility (ex-ante)": p.volatility,
                     "equity beta (ex-ante)": p.beta, "limited by": p.limited_by,
                     **{f"weight {s}": p.weights[s] for s in SLEEVES}})
    return pd.DataFrame(rows)[COLUMNS], pd.DataFrame(info).set_index("month")


@lru_cache(maxsize=32)
def walk_forward(rules: Rules = Rules(), costs: Costs = Costs()) -> dict:
    """Daily returns of the rules' decisions, after the fee, financing above 100% exposure and trading costs."""
    W, info = decisions(rules)
    info = info.copy()
    r = run_monthly(W, total_returns())
    lev = info["leverage"].reindex(r.index.to_period("M")).values
    r = r - costs.fee / 252 - costs.spread * np.clip(lev - 1, 0, None) / 252
    turnover = W[SLEEVES].diff().abs().sum(axis=1)                    # how much was traded at each rebalance
    turnover.iloc[0] = W[SLEEVES].iloc[0].abs().sum()
    first_days = r.groupby(r.index.to_period("M")).head(1).index
    r.loc[first_days] -= costs.trading * turnover.reindex(first_days.to_period("M")).values
    info["turnover"] = turnover.values
    return {"returns": r, "info": info, "weights": W}


def fixed_mix(weights: dict, months: pd.PeriodIndex) -> pd.Series:
    w = pd.Series(weights, dtype=float).reindex(COLUMNS).fillna(0.0)
    w["CASH"] = 1.0 - w[SLEEVES].sum()
    W = pd.DataFrame([w.values] * len(months), index=months, columns=COLUMNS)
    return run_monthly(W, total_returns())


@lru_cache(maxsize=32)
def history(rules: Rules = Rules(), costs: Costs = Costs(),
            equity_share: float = CLIENT["current_mix"]["EQUITIES"]) -> dict:
    """The rules' history next to the plan's own mix, bonds and equities (all rebalanced monthly)."""
    wf = walk_forward(rules, costs)
    months = wf["weights"].index
    returns = pd.DataFrame({
        PORTFOLIOS[0]: wf["returns"],
        PORTFOLIOS[1]: fixed_mix({"EQUITIES": equity_share, "BONDS": 1 - equity_share}, months),
        PORTFOLIOS[2]: fixed_mix({"BONDS": 1.0}, months),
        PORTFOLIOS[3]: fixed_mix({"EQUITIES": 1.0}, months),
    }).dropna()
    tb = tbill_returns()
    tables = {}
    for name, (a, b) in CFG["history_windows"].items():
        part = returns.loc[a:b] if (a or b) else returns
        tables[name] = pd.DataFrame({c: portfolio_stats(part[c], tb) for c in returns}).T
    yearly = (1 + returns).groupby(returns.index.year).prod() - 1
    return {"returns": returns, "tables": tables, "growth": growth_of_one(returns),
            "drawdown": returns.apply(drawdown), "calendar_years": yearly, "info": wf["info"]}
