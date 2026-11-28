"""Stress tests: TODAY's weights put through real crises (scenario analysis, not a track record), and harsh
hypothetical shocks. Weights are held fixed through each episode (a small simplification).

`equity_share` is the plan's own mix today (60% equities, the rest bonds), the comparison the board cares about.
"""
import pandas as pd

from .config import CFG, CLIENT, SLEEVES, STRATEGY
from .data import total_returns
from .mandate import MandatePortfolio

EPISODES = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in CFG["episodes"].items()}
SCENARIOS = {k: pd.Series(v, dtype=float).reindex(SLEEVES).fillna(0.0) for k, v in CFG["scenarios"].items()}
SEALED = pd.Timestamp(STRATEGY["oos_start"])
EQUITY_SHARE = CLIENT["current_mix"]["EQUITIES"]
PORTFOLIOS = ["Our mandate", "60/40 (the plan today)", "Bonds (the alternative)", "Equities (what was sold)"]


def _mandate_daily(p: MandatePortfolio, days: pd.DataFrame, strategy_flat: bool = False) -> pd.Series:
    x = days.copy()
    if strategy_flat:
        x["STRATEGY"] = x["CASH"]                          # the strategy only earns T-bills
    return x[SLEEVES] @ p.weights.values + p.cash * x["CASH"]


def _cumulative(r: pd.Series) -> tuple[float, float]:
    """(return over the episode, deepest fall from a peak inside it). The starting value counts as a peak, so a loss
    on the very first day is not missed."""
    v = (1 + r).cumprod()
    peak = v.cummax().clip(lower=1.0)
    return float(v.iloc[-1] - 1), float((v / peak - 1).min())


def _episode_returns(p: MandatePortfolio, days: pd.DataFrame, equity_share: float) -> pd.DataFrame:
    """Daily returns of the four portfolios we compare, inside one episode."""
    return pd.DataFrame({
        PORTFOLIOS[0]: _mandate_daily(p, days),
        PORTFOLIOS[1]: equity_share * days["EQUITIES"] + (1 - equity_share) * days["BONDS"],
        PORTFOLIOS[2]: days["BONDS"],
        PORTFOLIOS[3]: days["EQUITIES"],
    })


def replays(p: MandatePortfolio, equity_share: float = EQUITY_SHARE) -> pd.DataFrame:
    totals = total_returns()
    rows = []
    for name, (a, b) in EPISODES.items():
        days = totals.loc[a:b]
        r = _episode_returns(p, days, equity_share)
        mandate_end, mandate_worst = _cumulative(r[PORTFOLIOS[0]])
        rows.append({"crisis": name, "from": a.date(), "to": b.date(),
                     # worst point = deepest fall inside the episode (what the CIO sees on a statement); end = over the episode
                     "Our mandate, worst point": mandate_worst, "Our mandate, end": mandate_end,
                     "… if the strategy only earned T-bills, worst point":
                         _cumulative(_mandate_daily(p, days, strategy_flat=True))[1],
                     "60/40, worst point": _cumulative(r[PORTFOLIOS[1]])[1],
                     "Bonds, worst point": _cumulative(r[PORTFOLIOS[2]])[1],
                     "Equities, worst point": _cumulative(r[PORTFOLIOS[3]])[1],
                     "Strategy evidence": "sealed test" if a >= SEALED else "development period"})
    return pd.DataFrame(rows).set_index("crisis")


def replay_paths(p: MandatePortfolio, equity_share: float = EQUITY_SHARE) -> dict:
    """{crisis: daily value of each portfolio relative to the start (0 = start, −0.16 = down 16%)}."""
    totals = total_returns()
    return {name: (1 + _episode_returns(p, totals.loc[a:b], equity_share)).cumprod() - 1
            for name, (a, b) in EPISODES.items()}


def shock(p: MandatePortfolio, losses: pd.Series, equity_share: float = EQUITY_SHARE) -> dict:
    """One-off move of each sleeve (losses negative) -> result of the mandate, the plan's mix and bonds."""
    losses = losses.reindex(SLEEVES).fillna(0.0)
    return {"Our mandate": float(losses @ p.weights),
            "60/40": float(equity_share * losses["EQUITIES"] + (1 - equity_share) * losses["BONDS"]),
            "Bonds": float(losses["BONDS"])}


def hypothetical(p: MandatePortfolio, equity_share: float = EQUITY_SHARE) -> dict:
    table = pd.DataFrame({name: shock(p, s, equity_share) for name, s in SCENARIOS.items()}).T
    contributions = pd.DataFrame({name: p.weights * s for name, s in SCENARIOS.items()})
    return {"table": table, "contributions": contributions}
