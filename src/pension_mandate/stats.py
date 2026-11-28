"""Performance statistics, written out plainly."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe_standard_error(sharpe: float, years: float) -> float:
    """How uncertain a measured Sharpe ratio is (Lo, 2002): SE = sqrt((1 + SR^2 / 2) / years)."""
    return float(np.sqrt((1 + sharpe ** 2 / 2) / years))


def growth_of_one(returns: pd.Series | pd.DataFrame):
    return (1 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """How far below its previous peak the investment is, day by day. The starting value (1) counts as a peak."""
    value = growth_of_one(returns)
    return value / value.cummax().clip(lower=1.0) - 1


def excess_stats(excess: pd.Series) -> dict:
    """Statistics of daily returns over T-bills, with the Sharpe ratio's 95% range."""
    excess = excess.dropna()
    years = len(excess) / TRADING_DAYS
    mean = float(excess.mean() * TRADING_DAYS)
    vol = float(excess.std() * np.sqrt(TRADING_DAYS))
    sharpe = mean / vol
    se = sharpe_standard_error(sharpe, years)
    return {"return over T-bills": mean, "volatility": vol, "Sharpe": sharpe, "Sharpe low (95%)": sharpe - 1.96 * se,
            "Sharpe high (95%)": sharpe + 1.96 * se, "worst fall": float(drawdown(excess).min()), "years": years}


def portfolio_stats(total: pd.Series, tbill: pd.Series) -> dict:
    """Statistics of a portfolio's daily total returns."""
    total = total.dropna()
    tb = tbill.reindex(total.index).fillna(0.0)
    years = len(total) / TRADING_DAYS
    growth = float(growth_of_one(total).iloc[-1] ** (1 / years) - 1)
    tb_growth = float(growth_of_one(tb).iloc[-1] ** (1 / years) - 1)
    vol = float(total.std() * np.sqrt(TRADING_DAYS))
    return {"growth per year": growth, "over T-bills per year": growth - tb_growth, "volatility": vol,
            "Sharpe": float((total - tb).mean() * TRADING_DAYS / vol), "worst fall": float(drawdown(total).min()),
            "years": years}
