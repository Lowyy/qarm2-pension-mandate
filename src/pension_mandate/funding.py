"""Where the return objective comes from: the pension plan's own funding arithmetic.

Each year
    assets      A ← A × (1 + r) + contributions − pensions paid
    liabilities L ← L × (1 + d) + new benefits earned − pensions paid
where d is the discount rate the liabilities grow at. The plan is fully funded when A ≥ L. We solve for the return
r the WHOLE fund needs to get there within the board's horizon. A CIO sets a mandate's target from this, not from
a brochure.

`plan` is a dict with assets, liabilities, contributions, benefits_paid and new_benefits (any one currency unit);
by default the client of the config.
"""
import pandas as pd
from scipy.optimize import brentq

from .config import CLIENT

PLAN_KEYS = ("assets", "liabilities", "contributions", "benefits_paid", "new_benefits")
DEFAULT_PLAN = {k: float(CLIENT[k]) for k in PLAN_KEYS}


def path(r: float, d: float, years: int, plan: dict | None = None) -> pd.DataFrame:
    """Assets, liabilities and the funding ratio, year by year (year 0 = today)."""
    plan = plan or DEFAULT_PLAN
    A, L = plan["assets"], plan["liabilities"]
    rows = [(0, A, L)]
    for year in range(1, years + 1):
        A = A * (1 + r) + plan["contributions"] - plan["benefits_paid"]
        L = L * (1 + d) + plan["new_benefits"] - plan["benefits_paid"]
        rows.append((year, A, L))
    out = pd.DataFrame(rows, columns=["year", "assets", "liabilities"])
    out["funding_ratio"] = out["assets"] / out["liabilities"]
    return out


def project(r: float, d: float, years: int, plan: dict | None = None) -> tuple[float, float]:
    """Assets and liabilities after `years`."""
    last = path(r, d, years, plan).iloc[-1]
    return float(last["assets"]), float(last["liabilities"])


def required_return(d: float, years: int, plan: dict | None = None) -> float:
    """The yearly return on the whole fund that makes assets equal liabilities after `years` (NaN if none)."""
    def gap(r):
        A, L = project(r, d, years, plan)
        return A - L
    try:
        return float(brentq(gap, -0.5, 1.0))
    except ValueError:                                     # no return between −50% and +100% closes the gap
        return float("nan")


def required_table(rates=(0.045, 0.05, 0.055), horizons=(7, 10, 15), plan: dict | None = None) -> pd.DataFrame:
    return pd.DataFrame({f"discount rate {d:.1%}": [required_return(d, T, plan) for T in horizons] for d in rates},
                        index=[f"{T} years" for T in horizons])


def funded_ratio(plan: dict | None = None) -> float:
    plan = plan or DEFAULT_PLAN
    return plan["assets"] / plan["liabilities"]
