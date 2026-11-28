"""Build the data set the whole project runs on.

    python scripts/build_data.py                           # download prices + rebuild (needs: pip install yfinance)
    python scripts/build_data.py --offline                 # rebuild from data/raw only
    python scripts/build_data.py --strategy-source PATH    # also re-export the strategy's returns

The committed data are all the app needs; this script only shows, and can redo, how they were made.

1. Daily adjusted closes (dividends included) from Yahoo Finance. Only here: the app never downloads anything.
2. The month-end strategy's daily returns: the committed data/raw/strategy_daily.csv. Its owner can re-export it from
   the private research repository (books_daily.parquet) with --strategy-source: the return series only, never the rules.
3. Daily returns over T-bills on NYSE trading days, one column per sleeve -> data/processed/*.parquet.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "config" / "defaults.yaml", encoding="utf-8"))
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"
TICKERS = ["VTI", "EFA", "VBMFX", "GLD", "GC=F", "^IRX"]


def download_prices(start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    day_after = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    prices = yf.download(TICKERS, start=start, end=day_after, auto_adjust=True, progress=False)["Close"]
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    return prices[TICKERS]


def export_strategy(source: Path, start: str, end: str) -> pd.Series:
    """The month-end book ('C' in the research repo): daily returns over T-bills after trading costs."""
    s = pd.read_parquet(source)["C"].dropna().loc[start:end]
    s.name, s.index.name = "STRATEGY", "date"
    return s


def build_returns(prices: pd.DataFrame, strategy: pd.Series, start: str, end: str):
    nyse_days = prices["VTI"].dropna().index
    prices = prices.reindex(nyse_days).ffill(limit=5)
    simple = prices.pct_change()
    tbill = (prices["^IRX"].shift(1) / 100 / 252).fillna(0.0)      # yesterday's 13-week yield, for one day

    equities = 2 / 3 * simple["VTI"] + 1 / 3 * simple["EFA"]
    gold = simple["GLD"].where(prices["GLD"].shift(1).notna(), simple["GC=F"])
    total = pd.DataFrame({"EQUITIES": equities, "BONDS": simple["VBMFX"], "GOLD": gold})
    excess = total.sub(tbill, axis=0)
    excess["STRATEGY"] = strategy.reindex(nyse_days)                  # already over T-bills

    excess, tbill = excess.loc[start:end], tbill.loc[start:end]
    missing = excess.isna().sum()
    if missing.any():
        print("days without a return, set to 0:", missing[missing > 0].to_dict())
        excess = excess.fillna(0.0)
    return excess, tbill.rename("TBILL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use data/raw/prices_yahoo.csv instead of downloading")
    ap.add_argument("--strategy-source", type=Path, default=None,
                    help="the research repo's books_daily.parquet, to re-export the strategy's returns "
                         "(otherwise the committed data/raw/strategy_daily.csv is used)")
    args = ap.parse_args()
    start, end = CFG["data"]["start"], CFG["data"]["end"]
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    raw_prices = RAW / "prices_yahoo.csv"
    if args.offline and raw_prices.exists():
        prices = pd.read_csv(raw_prices, index_col=0, parse_dates=True)[TICKERS]
    else:
        prices = download_prices("2000-01-01", end)
        prices.to_csv(raw_prices, float_format="%.6f")

    raw_strategy = RAW / "strategy_daily.csv"
    if args.strategy_source is not None:
        export_strategy(args.strategy_source, start, end).to_csv(raw_strategy, float_format="%.8f", header=True)
    strategy = pd.read_csv(raw_strategy, index_col=0, parse_dates=True)["STRATEGY"]

    excess, tbill = build_returns(prices, strategy, start, end)
    excess.to_parquet(PROCESSED / "excess_daily.parquet")
    tbill.to_frame().to_parquet(PROCESSED / "tbill_daily.parquet")

    print(f"{len(excess)} days, {excess.index[0].date()} -> {excess.index[-1].date()}")
    summary = pd.DataFrame({"return over T-bills / yr": excess.mean() * 252, "volatility": excess.std() * np.sqrt(252)})
    summary["Sharpe"] = summary.iloc[:, 0] / summary.iloc[:, 1]
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
