"""Load the committed data (built by scripts/build_data.py). Nothing is downloaded here."""
from functools import lru_cache

import pandas as pd

from .config import ROOT, SLEEVES

PROCESSED = ROOT / "data" / "processed"


@lru_cache(maxsize=None)
def excess_returns() -> pd.DataFrame:
    """Daily returns over T-bills, one column per sleeve (the strategy before any fee), NYSE trading days."""
    return pd.read_parquet(PROCESSED / "excess_daily.parquet")[SLEEVES]


@lru_cache(maxsize=None)
def tbill_returns() -> pd.Series:
    """Daily return of 13-week T-bills."""
    return pd.read_parquet(PROCESSED / "tbill_daily.parquet")["TBILL"]


@lru_cache(maxsize=None)
def total_returns() -> pd.DataFrame:
    """Daily total returns: each sleeve's return over T-bills plus T-bills; CASH = T-bills."""
    totals = excess_returns().add(tbill_returns(), axis=0)
    totals["CASH"] = tbill_returns()
    return totals


@lru_cache(maxsize=None)
def monthly_excess() -> pd.DataFrame:
    """Monthly returns over T-bills (compounded daily), without the first, partial month."""
    daily = excess_returns()
    monthly = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    return monthly.iloc[1:]


def today_tbill_rate() -> float:
    """Today's T-bill rate, a year: the average of the last month of daily T-bill returns."""
    return float(tbill_returns().iloc[-21:].mean() * 252)
