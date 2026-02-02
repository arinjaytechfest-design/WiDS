# WiDS Final Project — Regime-Switching Portfolio (Kalman Trend + Vol + Corr)

Structure:
- 5 regimes via quantile thresholds (252d rolling)
- 3 signal blocks: Kalman trend, Kalman volatility, rolling correlation diagnostics
- Fixed regime → allocation table (BTC/NIFTY/GOLD + residual CASH)
- Causal backtest: decide at t, execute at t+1
- 0.1% transaction costs on L1 weight change
- Outputs: equity curve, weights, regime logs, metrics, plots, and split evaluation

## Install
```bash
pip install -r requirements.txt
```

## Run (Yahoo Finance)
```bash
python main.py --out outputs/run --mode yahoo
```

## Run (CSV mode)
```bash
python main.py --out outputs/run --mode csv --btc_csv path/to/btc.csv --nifty_csv path/to/nifty.csv --gold_csv path/to/gold.csv
```

## Outputs
- `equity.csv`, `daily_returns.csv`, `weights.csv`, `costs.csv`, `meta.csv`
- `metrics_full.csv`, `metrics_split1.csv`, `metrics_split2.csv`, `metrics_benchmark.csv`
- `equity.png`, `weights.png`
- `report/short_report.tex` 

