from __future__ import annotations

import argparse
import os
import pandas as pd

from config import RunCfg
from data.loader import load_prices_yahoo, load_prices_csvs
from backtest.engine import run_backtest
from analysis.reporting import compute_metrics, event_window_stats, plot_equity, plot_weights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("WiDS Final Project: Regime-Switching Portfolio w/ Kalman signals")
    p.add_argument("--out", type=str, default="outputs/run", help="Output directory")
    p.add_argument("--mode", type=str, choices=["yahoo","csv"], default="yahoo")
    p.add_argument("--btc", type=str, default=None)
    p.add_argument("--nifty", type=str, default=None)
    p.add_argument("--gold", type=str, default=None)
    p.add_argument("--btc_csv", type=str, default=None)
    p.add_argument("--nifty_csv", type=str, default=None)
    p.add_argument("--gold_csv", type=str, default=None)
    return p.parse_args()

def main() -> None:
    args = parse_args()
    cfg = RunCfg()

    os.makedirs(args.out, exist_ok=True)

    if args.mode == "yahoo":
        tickers = {
            "BTC": args.btc or cfg.universe.btc,
            "NIFTY": args.nifty or cfg.universe.nifty,
            "GOLD": args.gold or cfg.universe.gold,
        }
        panel = load_prices_yahoo(
            tickers=tickers,
            start=cfg.universe.start,
            end=cfg.universe.end,
            price_field=cfg.universe.price_field,
            cache_dir=os.path.join(args.out, "cache"),
        )
    else:
        if not (args.btc_csv and args.nifty_csv and args.gold_csv):
            raise ValueError("For --mode csv, provide --btc_csv --nifty_csv --gold_csv")
        panel = load_prices_csvs({"BTC": args.btc_csv, "NIFTY": args.nifty_csv, "GOLD": args.gold_csv})

    alloc_table = {
        0: cfg.alloc.strong_bull,
        1: cfg.alloc.weak_bull,
        2: cfg.alloc.sideways,
        3: cfg.alloc.weak_bear,
        4: cfg.alloc.strong_bear,
    }

    res = run_backtest(
        prices=panel.prices[["BTC","NIFTY","GOLD"]],
        trend_cfg={"q_level": cfg.trend.q_level, "q_vel": cfg.trend.q_vel, "r_obs": cfg.trend.r_obs},
        vol_cfg={"q_var": cfg.vol.q_var, "r_var": cfg.vol.r_var, "annualize": cfg.vol.annualize},
        corr_lookback=cfg.corr.lookback,
        regime_cfg={"lookback": cfg.regime.lookback, "q_levels": cfg.regime.q_levels, "strong_bull_vol_quantile": cfg.regime.strong_bull_vol_quantile},
        alloc_table=alloc_table,
        reb_cfg={
            "exec_lag_days": cfg.rebalance.exec_lag_days,
            "tc_bps": cfg.rebalance.tc_bps,
            "drift_trigger": cfg.rebalance.drift_trigger,
            "min_days_between": cfg.rebalance.min_days_between,
            "min_drift_after_min_days": cfg.rebalance.min_drift_after_min_days,
        },
    )

    # Benchmark: NIFTY buy-and-hold
    bh_equity = (1.0 + panel.rets["NIFTY"]).cumprod()
    bh_daily = panel.rets["NIFTY"]

    # Full-period metrics
    m_full = compute_metrics(res.equity.dropna(), res.daily_ret, res.weights)
    m_bh = compute_metrics(bh_equity.dropna(), bh_daily, pd.DataFrame({"NIFTY": 1.0}, index=bh_equity.index))

    # Splits
    split1 = cfg.split.split1_start
    split2 = cfg.split.split2_start

    def slice_metrics(eq, dr, w, start):
        eqs = eq.loc[start:].dropna()
        drs = dr.loc[start:]
        ws = w.loc[start:]
        return compute_metrics(eqs, drs, ws)

    m_split1 = slice_metrics(res.equity, res.daily_ret, res.weights, split1)
    m_split2 = slice_metrics(res.equity, res.daily_ret, res.weights, split2)

    # Event windows
    covid = event_window_stats(res.equity, "2020-02-15", "2020-03-31")
    covid_bh = event_window_stats(bh_equity, "2020-02-15", "2020-03-31")

    # Save outputs
    res.equity.to_csv(os.path.join(args.out, "equity.csv"))
    res.daily_ret.to_csv(os.path.join(args.out, "daily_returns.csv"))
    res.weights.to_csv(os.path.join(args.out, "weights.csv"))
    res.costs.to_csv(os.path.join(args.out, "costs.csv"))
    res.meta.to_csv(os.path.join(args.out, "meta.csv"))

    pd.Series(m_full).to_csv(os.path.join(args.out, "metrics_full.csv"))
    pd.Series(m_split1).to_csv(os.path.join(args.out, "metrics_split1.csv"))
    pd.Series(m_split2).to_csv(os.path.join(args.out, "metrics_split2.csv"))
    pd.Series(m_bh).to_csv(os.path.join(args.out, "metrics_benchmark.csv"))
    pd.Series({"covid_return_strategy": covid["window_return"], "covid_return_benchmark": covid_bh["window_return"]}).to_csv(os.path.join(args.out, "event_covid.csv"))

    # Plots
    plot_equity(res.equity, os.path.join(args.out, "equity.png"))
    plot_weights(res.weights, os.path.join(args.out, "weights.png"))

    # Print summary
    print("== Strategy (full period) ==")
    for k,v in m_full.items():
        print(f"{k:>18}: {v:.4f}" if isinstance(v,float) else f"{k:>18}: {v}")
    print("\n== Benchmark (NIFTY buy&hold) ==")
    for k,v in m_bh.items():
        print(f"{k:>18}: {v:.4f}" if isinstance(v,float) else f"{k:>18}: {v}")
    print("\nEvent (COVID crash window):", covid, "benchmark:", covid_bh)

if __name__ == "__main__":
    main()
