# The Diversified Return Mandate

QARM II group project (HEC Lausanne). A US corporate pension plan ($2bn, 95% funded) is selling $200M of equities
because they carry 91% of its risk. We propose to run that $200M as a **risk-budgeted futures mandate** — equities,
bonds, gold and our own month-end strategy, each causing a fixed share of the risk (30/30/30/10), with no return
forecast in the weights — and we judge it with **forward-looking simulations under three stated futures** (fair
pricing, risk parity's premise, history repeats).

| At the default settings | |
|---|---|
| Portfolio (share of NAV) | equities 19.4% · bonds 51.6% · gold 16.8% · month-end strategy 16.2% · exposure 1.04× · volatility 7.0% · equity beta 0.28 |
| Expected over T-bills (neutral · risk parity · history repeats) | + 1.8% · + 2.75% · + 6.0% |
| Beats bonds over 5 years (same three futures) | 70% · 68% · 99% of 10,000 simulated futures |
| Risk | 1-year CVaR 95% −11.9% · 2008 replayed −16.5% (60/40 −36.4%) · all 13 guidelines met |

## Run the app

Python 3.13:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app\main.py
```

(macOS / Linux: `.venv/bin/python` instead of `.venv\Scripts\python.exe`.) Run it from this folder, so Streamlit uses
the theme in `.streamlit/config.toml`. The first start takes about 20 seconds while the simulations and the history are
computed; after that every page answers within seconds.

## What is inside

```
app/                    the Streamlit app: main.py, ui/ (link to the model, settings, style, charts), views/ (one file per page)
src/pension_mandate/    the model
  risk_model.py         Ledoit–Wolf covariance of 5 years of daily returns
  risk_budget.py        risk-budgeting weights (each sleeve's share of the risk)
  mandate.py            the mandate's rules (size rule, caps) and the guidelines check
  expected_returns.py   the three futures: Black–Litterman equilibrium, equal Sharpe, history
  simulation.py         10,000 five-year futures: history's risk, assumed returns; CVaR
  backtest.py           the rules applied month by month since 2003, with only past data
  stress.py             real crises replayed and harsh one-off shocks
  funding.py            the plan's funding arithmetic (where the objective comes from)
  strategy.py           our month-end strategy's record
  optimizer.py          the mean–variance comparison
  app_api.py            what the app calls
config/defaults.yaml    every number and assumption
data/                   daily data, Aug 2002 – Sep 2026
scripts/build_data.py   how the data were built
```

## Data

Daily total returns from Yahoo Finance: VTI and EFA (equities, 2/3 US + 1/3 developed ex-US), VBMFX (bonds), GLD
(gold; COMEX gold futures before Nov 2004), the 13-week T-bill yield (^IRX). The month-end strategy is our own: we
publish its daily return series (`data/raw/strategy_daily.csv`), not its rules.

The client is fictional but internally consistent. Forward-looking figures are model estimates under stated
assumptions, not promises; history is shown as history. Academic project, not investment advice.
