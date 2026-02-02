from __future__ import annotations

import numpy as np
import pandas as pd

def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())

def annualized_return(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    total = float(equity.iloc[-1] / equity.iloc[0])
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return float(total ** (1.0 / max(years, 1e-9)) - 1.0)

def annualized_vol(daily_ret: pd.Series) -> float:
    return float(daily_ret.std(ddof=1) * np.sqrt(252.0))

def sharpe(daily_ret: pd.Series, rf: float = 0.0) -> float:
    mu = float(daily_ret.mean() * 252.0 - rf)
    sig = annualized_vol(daily_ret)
    return float(mu / sig) if sig > 1e-12 else 0.0

def sortino(daily_ret: pd.Series, rf: float = 0.0) -> float:
    downside = daily_ret[daily_ret < 0.0]
    dd = float(downside.std(ddof=1) * np.sqrt(252.0))
    mu = float(daily_ret.mean() * 252.0 - rf)
    return float(mu / dd) if dd > 1e-12 else 0.0

def calmar(equity: pd.Series) -> float:
    ar = annualized_return(equity)
    mdd = abs(max_drawdown(equity))
    return float(ar / mdd) if mdd > 1e-12 else 0.0

def turnover_l1(weights: pd.DataFrame) -> pd.Series:
    return weights.diff().abs().sum(axis=1).fillna(0.0).rename("turnover_l1")
