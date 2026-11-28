"""Our month-end strategy: what its record does and does not show.

Returns are before the mandate's fee (the strategy is ours and runs inside the mandate; the client pays one flat
fee on the whole mandate). The rules were fixed in advance and frozen before a sealed test starting Jan 2023, but they
were developed on 2000–22 data, so only the sealed test is independent evidence.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import MARKET, STRATEGY
from .data import excess_returns, monthly_excess
from .stats import TRADING_DAYS, drawdown, excess_stats, growth_of_one

SEALED = pd.Timestamp(STRATEGY["oos_start"])
WINDOWS = {"2002–2009 (development period)": ("2002-08-01", "2009-12-31"),
           "2010–2022 (development period)": ("2010-01-01", "2022-12-31"),
           "2023–2026 (sealed test)": (STRATEGY["oos_start"], None),
           "Whole record 2002–2026": (None, None)}


def spanning_regression(start=None) -> dict:
    """Strategy on the three market sleeves (daily): alpha = what the mandate's other sleeves cannot replicate."""
    R = excess_returns().loc[start:] if start else excess_returns()
    y, X = R["STRATEGY"].values, np.column_stack([np.ones(len(R)), R[MARKET].values])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    table = pd.DataFrame({"estimate": coef * np.r_[TRADING_DAYS, np.ones(3)], "std error": se * np.r_[TRADING_DAYS, np.ones(3)],
                          "t-stat": coef / se}, index=["alpha (a year)"] + [f"beta to {m.lower()}" for m in MARKET])
    return {"table": table, "alpha": float(coef[0] * TRADING_DAYS), "alpha_t": float(coef[0] / se[0]),
            "r2": float(1 - resid.var() / y.var())}


@lru_cache(maxsize=1)
def due_diligence() -> dict:
    s = excess_returns()["STRATEGY"]
    eq = excess_returns()["EQUITIES"]
    rows = {k: excess_stats(s.loc[a:b] if (a or b) else s) for k, (a, b) in WINDOWS.items()}
    rows["Equities, whole record (for comparison)"] = excess_stats(eq)
    m = monthly_excess()
    down = m["EQUITIES"] < 0
    corr = pd.DataFrame({"all months": m[MARKET].corrwith(m["STRATEGY"]),
                         "months equities fell": m.loc[down, MARKET].corrwith(m.loc[down, "STRATEGY"])})
    sealed = rows["2023–2026 (sealed test)"]
    full = rows["Whole record 2002–2026"]
    roll = s.rolling(TRADING_DAYS)
    return {
        "kpis": {"sharpe_full": full["Sharpe"], "sharpe_sealed": sealed["Sharpe"],
                 "sealed_low": sealed["Sharpe low (95%)"], "sealed_high": sealed["Sharpe high (95%)"],
                 "sealed_years": sealed["years"], "vol": full["volatility"], "worst_fall": full["worst fall"],
                 "corr_equities": float(corr.loc["EQUITIES", "all months"]),
                 "time_in_market": float((s.abs() > 1e-12).mean()), "capacity": float(STRATEGY["capacity_usd"])},
        "table": pd.DataFrame(rows).T,
        "growth": pd.DataFrame({"Month-end strategy": growth_of_one(s), "Equities": growth_of_one(eq)}),
        "drawdown": drawdown(s),
        "rolling_sharpe": (roll.mean() / roll.std() * np.sqrt(TRADING_DAYS)).dropna(),
        "correlations": corr,
        "spanning": spanning_regression(),
        "spanning_sealed": spanning_regression(SEALED),
    }
