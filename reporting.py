from __future__ import annotations

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from backtest.metrics import annualized_return, annualized_vol, sharpe, sortino, max_drawdown, calmar, turnover_l1

def compute_metrics(equity: pd.Series, daily_ret: pd.Series, weights: pd.DataFrame) -> dict:
    return {
        "TotalReturnPct": float((equity.iloc[-1] / equity.iloc[0] - 1.0) * 100.0),
        "AnnReturn": annualized_return(equity),
        "AnnVol": annualized_vol(daily_ret),
        "Sharpe": sharpe(daily_ret),
        "Sortino": sortino(daily_ret),
        "MaxDrawdown": max_drawdown(equity),
        "Calmar": calmar(equity),
        "AvgDailyTurnover": float(turnover_l1(weights).mean()),
        "P95Turnover": float(turnover_l1(weights).quantile(0.95)),
        "FinalEquity": float(equity.iloc[-1]),
    }

def event_window_stats(equity: pd.Series, start: str, end: str) -> dict:
    s = equity.loc[start:end].dropna()
    if len(s) < 2:
        return {"window_return": 0.0}
    return {"window_return": float(s.iloc[-1] / s.iloc[0] - 1.0)}

def plot_equity(equity: pd.Series, out_path: str) -> None:
    plt.figure()
    equity.dropna().plot()
    plt.title("Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_weights(weights: pd.DataFrame, out_path: str) -> None:
    plt.figure()
    weights[["BTC","NIFTY","GOLD","CASH"]].fillna(0.0).plot()
    plt.title("Portfolio Weights")
    plt.xlabel("Date")
    plt.ylabel("Weight")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
