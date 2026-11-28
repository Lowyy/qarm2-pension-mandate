"""The mandate's rules, and the check against the client's guidelines.

Rules (applied at every monthly rebalance, with data up to that day only):
  1. Risk model: Ledoit–Wolf covariance of the last 5 years of daily returns.
  2. Risk budgets: equities, bonds, gold 30% of the risk each, our month-end strategy 10%  ->  unlevered weights.
  3. Size: scale the whole portfolio to the 7% volatility target, but never above 1.25x exposure (our operating cap
     under the client's 2x: calm periods understate risk, as 2007 showed) and never above an equity beta of 0.28
     (our operating limit under the client's 0.30). Whichever is tightest decides.
  4. Implementation: futures on each sleeve, the capital kept in T-bills as collateral.

`Rules` and `Costs` hold these settings in one object each, so the app can change them and every result can be
cached on them.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import MANDATE, RFP, SLEEVES, STRATEGY
from .risk_budget import equity_beta, risk_budget_weights, risk_shares


@dataclass(frozen=True)
class Rules:
    """Everything the monthly rebuild depends on. Budgets are in SLEEVES order (equities, bonds, gold, strategy)."""
    vol_target: float = float(MANDATE["vol_target"])
    budgets: tuple = tuple(float(MANDATE["risk_budgets"][s]) for s in SLEEVES)
    max_leverage: float = float(MANDATE["max_leverage"])
    beta_cap: float = float(MANDATE["beta_cap"])
    window_days: int = int(MANDATE["cov_window_days"])

    def budget_series(self) -> pd.Series:
        return pd.Series(self.budgets, index=SLEEVES, dtype=float)


@dataclass(frozen=True)
class Costs:
    """What running the mandate costs, a year (trading: per unit of turnover)."""
    fee: float = float(MANDATE["fee"])
    spread: float = float(MANDATE["borrow_spread"])
    trading: float = float(MANDATE["trading_cost"])

    def running(self, leverage: float) -> float:
        """The flat fee plus financing on the exposure above 100% of NAV."""
        return self.fee + self.spread * max(leverage - 1.0, 0.0)


@dataclass
class MandatePortfolio:
    weights: pd.Series          # exposure per sleeve as a share of NAV (after scaling)
    unlevered: pd.Series        # the risk-budget weights before scaling (sum to 1)
    leverage: float             # gross exposure / NAV
    volatility: float           # ex-ante, after scaling
    beta: float                 # ex-ante equity beta, after scaling
    risk_shares: pd.Series      # share of the mandate's risk per sleeve
    limited_by: str             # which rule set the size: "volatility target", "exposure cap" or "beta limit"
    candidates: dict = field(default_factory=dict)   # the exposure each of the three rules would allow

    @property
    def cash(self) -> float:
        """NAV minus exposure: positive = spare T-bills, negative = financed through futures."""
        return 1.0 - float(self.weights.sum())


def build(Sigma: pd.DataFrame, budgets: pd.Series, vol_target: float,
          max_leverage: float = MANDATE["max_leverage"], beta_cap: float = MANDATE["beta_cap"]) -> MandatePortfolio:
    S = Sigma.loc[SLEEVES, SLEEVES].values
    b = budgets.reindex(SLEEVES).values
    active = b > 1e-12                                     # a sleeve with a 0% budget is simply left out
    w = np.zeros(len(SLEEVES))
    w[active] = risk_budget_weights(S[np.ix_(active, active)], b[active])
    vol = float(np.sqrt(w @ S @ w))
    beta = equity_beta(w, S)
    sizes = {"volatility target": vol_target / vol,
             "exposure cap": float(max_leverage),
             "beta limit": beta_cap / beta if beta > 0 else np.inf}
    limited_by = min(sizes, key=sizes.get)                 # the tightest rule decides
    lev = sizes[limited_by]
    shares = np.zeros(len(SLEEVES))
    shares[active] = risk_shares(w[active], S[np.ix_(active, active)])
    return MandatePortfolio(weights=pd.Series(lev * w, index=SLEEVES), unlevered=pd.Series(w, index=SLEEVES),
                            leverage=float(lev), volatility=float(lev * vol), beta=float(lev * beta),
                            risk_shares=pd.Series(shares, index=SLEEVES), limited_by=limited_by,
                            candidates={k: float(v) for k, v in sizes.items()})


def build_with(Sigma: pd.DataFrame, rules: Rules) -> MandatePortfolio:
    """Same as build(), with every setting taken from one Rules object."""
    return build(Sigma, rules.budget_series(), rules.vol_target, rules.max_leverage, rules.beta_cap)


def exposures(p: MandatePortfolio, mandate_size: float) -> dict:
    """Implementation numbers the guidelines limit."""
    gross = float(p.weights.abs().sum())
    return {"gross": gross,
            "duration": float(p.weights["BONDS"] * MANDATE["bond_duration"]),
            "fx": float(p.weights["EQUITIES"] * MANDATE["fx_share_of_equities"]),
            "margin": float(MANDATE["initial_margin"] * gross),                  # share of NAV
            "collateral_multiple": 1.0 / (MANDATE["initial_margin"] * gross),   # NAV in T-bills / initial margin
            "strategy_notional": float(p.weights["STRATEGY"] * mandate_size)}


def compliance(p: MandatePortfolio, mandate_size: float, cvar_95: float, stress_losses: dict,
               stress_limit: float = RFP["stress_limit"], fee: float = MANDATE["fee"],
               rules: Rules = Rules()) -> pd.DataFrame:
    """Every hard guideline next to today's value: 13 rows, columns Guideline, Limit, Today, Passed.

    cvar_95 and stress_losses are losses as negative returns; stress_losses = {crisis name: deepest fall}.
    The limits are the client's (RFP); the text also shows our tighter operating limits (rules)."""
    x = exposures(p, mandate_size)
    lo, hi = RFP["vol_range"]
    rows = [
        ("Volatility (ex-ante)", f"{lo:.0%}–{hi:.0%}, target {RFP['vol_target']:.0%}", f"{p.volatility:.1%}",
         lo - 1e-9 <= p.volatility <= hi + 1e-9),
        ("Equity beta (ex-ante)", f"≤ {RFP['beta_limit']:.2f} (we operate ≤ {rules.beta_cap:.2f})", f"{p.beta:.2f}",
         p.beta <= RFP["beta_limit"] + 1e-9),
        ("Largest sleeve's share of risk", f"≤ {RFP['max_sleeve_risk']:.0%}", f"{p.risk_shares.max():.0%}",
         p.risk_shares.max() <= RFP["max_sleeve_risk"] + 1e-9),
        ("Our strategy's share of risk", f"≤ {RFP['max_strategy_risk']:.0%}", f"{p.risk_shares['STRATEGY']:.0%}",
         p.risk_shares["STRATEGY"] <= RFP["max_strategy_risk"] + 1e-9),
        ("Gross exposure", f"≤ {RFP['max_gross']:.1f}× (we operate ≤ {rules.max_leverage:.2f}×)", f"{x['gross']:.2f}×",
         x["gross"] <= RFP["max_gross"] + 1e-9),
        ("Interest-rate duration", f"≤ {RFP['max_duration']:.0f} years", f"{x['duration']:.1f} years",
         x["duration"] <= RFP["max_duration"] + 1e-9),
        ("1-year CVaR 95% (neutral case)", f"loss ≤ {RFP['cvar_limit']:.0%}", f"{-cvar_95:.1%} loss",
         -cvar_95 <= RFP["cvar_limit"] + 1e-9),
    ]
    for crisis, loss in stress_losses.items():             # one row per crisis replayed (2008 and 2022)
        rows.append((f"{crisis} replayed, peak-to-trough", f"loss ≤ {stress_limit:.0%}", f"{-loss:.1%} loss",
                     -loss <= stress_limit + 1e-9))
    rows += [
        ("Unhedged foreign currency", f"≤ {RFP['max_fx']:.0%} of NAV", f"{x['fx']:.1%}", x["fx"] <= RFP["max_fx"] + 1e-9),
        ("T-bills ÷ initial margin", f"≥ {RFP['collateral_multiple']:.0f}×", f"{x['collateral_multiple']:.0f}×",
         x["collateral_multiple"] >= RFP["collateral_multiple"]),
        ("Fee", f"≤ {RFP['fee_limit']:.2%}", f"{fee:.2%} flat, no performance fee", fee <= RFP["fee_limit"] + 1e-12),
        ("Strategy position vs capacity", f"≤ ${STRATEGY['capacity_usd'] / 1e6:.0f}M",
         f"${x['strategy_notional'] / 1e6:.0f}M", x["strategy_notional"] <= STRATEGY["capacity_usd"]),
    ]
    return pd.DataFrame(rows, columns=["Guideline", "Limit", "Today", "Passed"])
