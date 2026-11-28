"""Risk model (course LN3): the covariance of daily returns, cleaned with Ledoit–Wolf shrinkage.

The sample covariance's off-diagonal terms are noisy, and anything built on them chases that noise. Ledoit and Wolf
(2004) pull the sample matrix towards a simple target (every pair has the same, average correlation) by exactly the
amount the data justify.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import MANDATE, SLEEVES
from .data import excess_returns

MIN_DAYS = 252


def ledoit_wolf_constant_correlation(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns (delta * F + (1 - delta) * S, delta): sample covariance S shrunk towards the constant-correlation
    target F with the optimal intensity delta in [0, 1] (Ledoit & Wolf 2004)."""
    x = X - X.mean(axis=0)
    t, n = x.shape
    S = x.T @ x / t
    var = np.diag(S)
    sd = np.sqrt(var)
    avg_corr = ((S / np.outer(sd, sd)).sum() - n) / (n * (n - 1))
    F = avg_corr * np.outer(sd, sd)
    np.fill_diagonal(F, var)
    y = x ** 2
    pi_mat = y.T @ y / t - S ** 2                                  # estimation noise of each entry of S
    theta = (x ** 3).T @ x / t - var[:, None] * S
    np.fill_diagonal(theta, 0.0)
    rho = np.trace(pi_mat) + avg_corr * ((sd[None, :] / sd[:, None]) * theta).sum()
    gamma = np.linalg.norm(S - F, "fro") ** 2                      # distance between S and the target
    delta = float(np.clip((pi_mat.sum() - rho) / gamma / t, 0.0, 1.0))
    return delta * F + (1 - delta) * S, delta


@lru_cache(maxsize=4096)
def covariance(end=None, window_days: int | None = None) -> tuple[pd.DataFrame, float]:
    """Annualised covariance of the four sleeves from the last `window_days` daily returns (default 5 years)
    up to `end` (inclusive; expanding while less history exists), and the shrinkage intensity used."""
    window = int(window_days or MANDATE["cov_window_days"])
    R = excess_returns()
    if end is not None:
        R = R.loc[:end]
    R = R.iloc[-window:]
    if len(R) < MIN_DAYS:
        raise ValueError(f"only {len(R)} days of data before {end}")
    S, delta = ledoit_wolf_constant_correlation(R.values)
    return pd.DataFrame(S * 252, index=SLEEVES, columns=SLEEVES), delta


def correlation(Sigma: pd.DataFrame) -> pd.DataFrame:
    sd = np.sqrt(np.diag(Sigma.values))
    return pd.DataFrame(Sigma.values / np.outer(sd, sd), index=Sigma.index, columns=Sigma.columns)
