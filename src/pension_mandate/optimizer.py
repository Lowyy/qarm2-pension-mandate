"""Why we don't let a mean–variance optimizer pick the weights (course LN1–2), shown, not just claimed.

For each return case we ask the optimizer for the highest expected return under the SAME limits as our mandate
(7% volatility, equity beta ≤ 0.28, long-only, exposure ≤ 1.25× NAV, our operating cap):
    maximise μ'w   subject to  w'Σw ≤ 0.07²,  β(w) ≤ 0.28,  w ≥ 0,  Σw ≤ 1.25
Its answer swings with whichever return assumption it is fed (all in, or nothing, in our strategy), while the
risk-budget weights do not depend on returns at all.
"""
import cvxpy as cp
import numpy as np
import pandas as pd

from .config import MANDATE, SLEEVES


def best_return_weights(mu: pd.Series, Sigma: pd.DataFrame, vol_cap: float,
                        beta_cap: float = MANDATE["beta_cap"], max_gross: float = MANDATE["max_leverage"]) -> pd.Series:
    S = Sigma.loc[SLEEVES, SLEEVES].values
    L = np.linalg.cholesky(S + 1e-12 * np.eye(len(S)))
    w = cp.Variable(len(SLEEVES), nonneg=True)
    beta = (S @ w)[0] / S[0, 0]
    problem = cp.Problem(cp.Maximize(mu.reindex(SLEEVES).values @ w),
                         [cp.sum_squares(L.T @ w) <= vol_cap ** 2, beta <= beta_cap, cp.sum(w) <= max_gross])
    problem.solve(solver=cp.CLARABEL)
    out = np.clip(w.value, 0.0, None) if w.value is not None else np.zeros(len(SLEEVES))
    return pd.Series(np.where(out < 1e-6, 0.0, out), index=SLEEVES)
