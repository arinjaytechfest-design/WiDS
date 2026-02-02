from __future__ import annotations

import pandas as pd

def rolling_corr_mats(returns: pd.DataFrame, lookback: int = 60) -> dict[pd.Timestamp, pd.DataFrame]:
    mats: dict[pd.Timestamp, pd.DataFrame] = {}
    for t in range(lookback, len(returns)):
        window = returns.iloc[t - lookback:t]
        mats[returns.index[t]] = window.corr()
    return mats

def avg_offdiag_corr(c: pd.DataFrame) -> float:
    m = c.copy()
    for i in m.index:
        m.loc[i, i] = pd.NA
    return float(m.stack().mean())
