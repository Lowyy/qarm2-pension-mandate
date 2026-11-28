"""Forward-looking expected returns (course LN4) — used only to JUDGE the mandate, never to build it.

The mandate's weights come from risk budgeting (no expected returns). But "will it meet the objective?" needs an
assumption about future returns. We never use past averages as a forecast on their own; we show three cases:

  neutral      Black–Litterman equilibrium. Reverse-optimise the world market portfolio:  π = δ Σ w_market,
               with δ set so the market portfolio has a Sharpe ratio of 0.35. Each sleeve earns what its
               contribution to world-market risk deserves. Harsh on us: in equilibrium no mix beats the market.
  risk_parity  Every market sleeve earns the same Sharpe ratio (0.30): μ_i = 0.30 × σ_i. Risk parity's own premise.
  history      The future looks like the past: each sleeve earns its 2002–26 average. The optimistic bound.

The month-end strategy has zero market weight, so equilibrium gives it almost nothing (its tiny link to the
market). In the neutral and risk-parity cases we add an explicit, user-chosen share of its sealed-test edge.
"""
import numpy as np
import pandas as pd

from .config import ASSUMPTIONS, MARKET, SLEEVES, STRATEGY
from .data import excess_returns, monthly_excess


def market_weights(market_values: dict | None = None) -> pd.Series:
    """The world market portfolio: each sleeve's market value ($tn) over the total. Our strategy has none."""
    values = pd.Series(market_values or ASSUMPTIONS["market_values_tn"], dtype=float).reindex(SLEEVES).fillna(0.0)
    return values / values.sum()


def equilibrium(Sigma: pd.DataFrame, market_sharpe: float, market_values: dict | None = None) -> pd.Series:
    """π = δ Σ w_m with δ = Sharpe_m / σ_m, so the market portfolio earns Sharpe_m × σ_m (reverse optimisation)."""
    w = market_weights(market_values)
    vol_m = float(np.sqrt(w @ Sigma @ w))
    delta = market_sharpe / vol_m
    return delta * (Sigma @ w)


def equal_sharpe(Sigma: pd.DataFrame, sharpe: float, strategy_prior: float) -> pd.Series:
    mu = pd.Series({s: sharpe * float(np.sqrt(Sigma.loc[s, s])) for s in MARKET})
    mu["STRATEGY"] = strategy_prior                      # no free premium for the strategy: only its edge, added later
    return mu.reindex(SLEEVES)


def historical() -> pd.Series:
    """Average monthly return over T-bills, 2002–26, as a yearly figure (the 'history repeats' case)."""
    return monthly_excess().mean() * 12


def sealed_test_edge() -> float:
    """The strategy's average return over T-bills in its sealed test (2023 →), a year, before the mandate fee."""
    s = excess_returns()["STRATEGY"].loc[STRATEGY["oos_start"]:]
    return float(s.mean() * 252)


def case_means(case: str, Sigma: pd.DataFrame, market_sharpe: float, equal_sharpe_ratio: float,
               edge_kept: float, market_values: dict | None = None) -> pd.Series:
    """Expected return over T-bills of each sleeve, a year, under one of the three cases."""
    pi = equilibrium(Sigma, market_sharpe, market_values)
    if case == "history":
        return historical().reindex(SLEEVES)
    mu = pi.copy() if case == "neutral" else equal_sharpe(Sigma, equal_sharpe_ratio, float(pi["STRATEGY"]))
    mu["STRATEGY"] = mu["STRATEGY"] + edge_kept * sealed_test_edge()
    return mu


def required_strategy_sharpe(weights: pd.Series, Sigma: pd.DataFrame, mandate_sharpe: float) -> float:
    """Black–Litterman in reverse: the Sharpe ratio the strategy must have for its current weight to be the
    mean–variance optimum, if the mandate as a whole earns `mandate_sharpe`."""
    w = weights.reindex(SLEEVES).values
    S = Sigma.values
    delta = mandate_sharpe / float(np.sqrt(w @ S @ w))
    implied = delta * (S @ w)
    i = SLEEVES.index("STRATEGY")
    return float(implied[i] / np.sqrt(S[i, i]))


def statistical_trust(Sigma: pd.DataFrame, tau: float = ASSUMPTIONS["tau"]) -> float:
    """How much of the sealed-test edge Black–Litterman would credit if the view's uncertainty Ω were the
    sealed test's own standard error: trust = τσ²_ε / (τσ²_ε + SE²), σ²_ε = the strategy's variance that the
    market sleeves cannot explain."""
    S = Sigma.values
    m = [SLEEVES.index(s) for s in MARKET]
    c = SLEEVES.index("STRATEGY")
    beta = np.linalg.solve(S[np.ix_(m, m)], S[m, c])
    P = np.zeros(len(SLEEVES)); P[m] = -beta; P[c] = 1.0
    residual_var = float(P @ S @ P)
    s = excess_returns()["STRATEGY"].loc[STRATEGY["oos_start"]:]
    se2 = float((s.std() * np.sqrt(252)) ** 2 / (len(s) / 252))
    return tau * residual_var / (tau * residual_var + se2)
