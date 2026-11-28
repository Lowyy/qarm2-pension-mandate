"""Forward-looking simulation: 10,000 possible five-year futures.

We keep history's RISK but not its RETURNS:
  - Each simulated month is a real month from 2002–26, drawn in blocks (stationary bootstrap, mean block 6 months).
    That keeps fat tails, volatility clustering and how the sleeves moved together in crises.
  - Every series is re-centred: subtract its historical average, add the assumed forward-looking average
    (from expected_returns.py). So the simulation answers "what if the future has this much return, with the kind
    of risk we have actually seen?"
  - Neutral and risk-parity cases: the strategy's months are drawn independently of the markets' months, so its
    past gains during crises cannot line up with market crises (conservative). History case: all four together,
    exactly as they happened.

The number of paths, the mean block length, the seed, the costs and the T-bill rate all have defaults from the
config and can be changed by passing them in.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import MANDATE, RFP, SIMULATION, SLEEVES
from .data import monthly_excess, today_tbill_rate

N, H = int(SIMULATION["paths"]), int(SIMULATION["horizon_months"])
MEAN_BLOCK, SEED = float(SIMULATION["mean_block_months"]), int(SIMULATION["seed"])
_MONTHLY = monthly_excess()[SLEEVES]
_DEMEANED = (_MONTHLY - _MONTHLY.mean()).values          # history's shape, without its averages
RF = today_tbill_rate()
RF_M = (1 + RF) ** (1 / 12) - 1


def _stationary_bootstrap(n_obs: int, rng: np.random.Generator, n_paths: int = N,
                          mean_block: float = MEAN_BLOCK) -> np.ndarray:
    """Indices of historical months: continue the current block, or (with prob 1/mean_block) jump to a random month."""
    idx = np.empty((n_paths, H), dtype=int)
    idx[:, 0] = rng.integers(0, n_obs, n_paths)
    for t in range(1, H):
        jump = rng.random(n_paths) < 1.0 / mean_block
        idx[:, t] = np.where(jump, rng.integers(0, n_obs, n_paths), (idx[:, t - 1] + 1) % n_obs)
    return idx


@lru_cache(maxsize=8)
def bootstrap_indices(n_paths: int = N, mean_block: float = MEAN_BLOCK, seed: int = SEED):
    """Two independent sets of month indices: one for the markets, one for our strategy."""
    rng = np.random.default_rng(int(seed))
    markets = _stationary_bootstrap(len(_MONTHLY), rng, int(n_paths), float(mean_block))
    strategy = _stationary_bootstrap(len(_MONTHLY), rng, int(n_paths), float(mean_block))
    return markets, strategy


_IDX_MARKETS, _IDX_STRATEGY = bootstrap_indices()          # the default draw (used by the tests)


def sleeve_paths(mu_annual: pd.Series, joint: bool, n_paths: int = N, mean_block: float = MEAN_BLOCK,
                 seed: int = SEED) -> np.ndarray:
    """(n_paths, H, 4) monthly returns over T-bills, re-centred on mu_annual (a yearly arithmetic average)."""
    idx_markets, idx_strategy = bootstrap_indices(n_paths, mean_block, seed)
    mu_m = mu_annual.reindex(SLEEVES).values / 12
    paths = _DEMEANED[idx_markets] + mu_m
    if not joint:
        s = SLEEVES.index("STRATEGY")
        paths[:, :, s] = _DEMEANED[idx_strategy, s] + mu_m[s]
    return paths


def running_cost(leverage: float, fee: float = MANDATE["fee"], spread: float = MANDATE["borrow_spread"]) -> float:
    """Yearly cost of the mandate: the flat fee plus financing on exposure above 100% of NAV."""
    return fee + spread * max(leverage - 1.0, 0.0)


def mandate_excess(paths: np.ndarray, weights: pd.Series, leverage: float, fee: float = MANDATE["fee"],
                   spread: float = MANDATE["borrow_spread"]) -> np.ndarray:
    """(n_paths, H) monthly returns over T-bills of the mandate, after its fee and financing."""
    return paths @ weights.reindex(SLEEVES).values - running_cost(leverage, fee, spread) / 12


def wealth(excess_m: np.ndarray, rf: float = RF) -> np.ndarray:
    """(n_paths, H + 1) value of $1 invested today, month by month (column 0 = today = 1)."""
    rf_m = (1 + rf) ** (1 / 12) - 1
    grown = np.cumprod(1 + rf_m + excess_m, axis=1)
    return np.concatenate([np.ones((len(excess_m), 1)), grown], axis=1)


def outcomes(excess_m: np.ndarray, rf: float = RF) -> dict:
    """Per-path results of a portfolio's monthly returns over T-bills (T-bills held at the rate rf)."""
    rf_m = (1 + rf) ** (1 / 12) - 1
    months = excess_m.shape[1]
    value = wealth(excess_m, rf)
    five_year = value[:, -1] ** (12 / months) - 1 - rf
    worst_fall = (value / np.maximum.accumulate(value, axis=1) - 1).min(axis=1)
    one_year = value[:, 12] - (1 + rf_m) ** 12
    return {"five_year": five_year, "one_year": one_year, "worst_fall": worst_fall}


def summary(excess_m: np.ndarray, rf: float = RF, objective: float = RFP["objective_over_tbills"]) -> dict:
    o = outcomes(excess_m, rf)
    one = o["one_year"]
    q05, q01 = np.quantile(one, 0.05), np.quantile(one, 0.01)
    return {
        "median 5-yr return over T-bills": float(np.median(o["five_year"])),
        "5-yr return, bad case (5th pct)": float(np.quantile(o["five_year"], 0.05)),
        "5-yr return, good case (95th pct)": float(np.quantile(o["five_year"], 0.95)),
        "P(5 yrs ≥ objective)": float(np.mean(o["five_year"] >= objective)),
        "P(5 yrs below T-bills)": float(np.mean(o["five_year"] < 0)),
        "1-yr VaR 95%": float(q05),
        "1-yr CVaR 95%": float(one[one <= q05].mean()),
        "1-yr CVaR 99%": float(one[one <= q01].mean()),
        "worst fall in 5 yrs (median)": float(np.median(o["worst_fall"])),
        "worst fall in 5 yrs (1 in 20)": float(np.quantile(o["worst_fall"], 0.05)),
        "P(fall > 20% within 5 yrs)": float(np.mean(o["worst_fall"] < -0.20)),
    }
