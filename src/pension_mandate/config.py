"""Defaults, names, and the one input object the app passes around.

Every number lives in config/defaults.yaml. `Inputs` holds what a user can change in the app: which return case to
believe, how much of our strategy's edge to count on, and the mandate's two design knobs. It is frozen, so it can be
used as a cache key.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "config" / "defaults.yaml", encoding="utf-8"))

SLEEVE_INFO = pd.DataFrame(CFG["sleeves"]).T          # label, proxy, instrument, color
SLEEVES = list(SLEEVE_INFO.index)                      # EQUITIES, BONDS, GOLD, STRATEGY
MARKET = SLEEVES[:3]                                   # the three market sleeves
LABELS = SLEEVE_INFO["label"].to_dict()
CLIENT, RFP, MANDATE, STRATEGY = CFG["client"], CFG["rfp"], CFG["mandate"], CFG["strategy"]
ASSUMPTIONS, CASES, SIMULATION = CFG["assumptions"], CFG["cases"], CFG["simulation"]
CASE_LABELS = {k: v["long"] for k, v in CASES.items()}


@dataclass(frozen=True)
class Inputs:
    # --- what we assume about the future (the proof)
    case: str = "neutral"                                    # neutral | risk_parity | history
    edge_kept: float = float(ASSUMPTIONS["edge_kept"])        # share of the strategy's sealed-test edge we count on
    market_sharpe: float = float(ASSUMPTIONS["market_sharpe"])
    equal_sharpe: float = float(ASSUMPTIONS["equal_sharpe"])
    # --- the mandate's design
    vol_target: float = float(MANDATE["vol_target"])
    strategy_risk: float = float(MANDATE["risk_budgets"]["STRATEGY"])
    # --- the client's funding assumptions
    discount_rate: float = float(CLIENT["discount_rate"])
    horizon_years: int = int(CLIENT["horizon_years"])

    def with_(self, **changes) -> "Inputs":
        return replace(self, **changes)

    def budgets(self) -> pd.Series:
        """Risk budgets: the strategy's share, the rest split equally between the three market sleeves."""
        rest = (1.0 - self.strategy_risk) / 3
        return pd.Series({"EQUITIES": rest, "BONDS": rest, "GOLD": rest, "STRATEGY": self.strategy_risk})


DEFAULT = Inputs()
