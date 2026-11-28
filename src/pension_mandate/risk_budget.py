"""Risk budgeting (course LN5–6): weights chosen so each sleeve causes a chosen share of the portfolio's risk.

A sleeve's risk contribution (Euler) is RC_i = w_i (Σw)_i / σ_p; the contributions add up to σ_p. Its "share of risk"
is RC_i / σ_p. Risk budgeting fixes those shares (e.g. 30/30/30/10) and solves for the weights. It needs only the
covariance — no expected returns — which is why we use it: our return forecasts did not survive out-of-sample tests.

The weights come from the convex problem of Maillard, Roncalli & Teïletche (2010) / Spinu (2013):
    minimise ½ y'Σy − Σ b_i ln(y_i),   then w = y / Σy
whose solution has exactly w_i (Σw)_i / w'Σw = b_i.
"""
import numpy as np
from scipy.optimize import minimize


def risk_budget_weights(S: np.ndarray, budgets: np.ndarray) -> np.ndarray:
    """Long-only weights (summing to 1) whose shares of risk equal `budgets`."""
    b = np.asarray(budgets, float)
    b = b / b.sum()
    result = minimize(lambda y: 0.5 * y @ S @ y - b @ np.log(y), np.full(len(b), 1.0 / len(b)),
                      jac=lambda y: S @ y - b / y, bounds=[(1e-10, None)] * len(b), method="L-BFGS-B",
                      options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000})
    return result.x / result.x.sum()


def risk_shares(w: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Each sleeve's share of the portfolio's variance (they sum to 1)."""
    return w * (S @ w) / (w @ S @ w)


def equity_beta(w: np.ndarray, S: np.ndarray, equity_index: int = 0) -> float:
    """Beta of the portfolio to the equity sleeve: Cov(portfolio, equities) / Var(equities)."""
    return float((S @ w)[equity_index] / S[equity_index, equity_index])
