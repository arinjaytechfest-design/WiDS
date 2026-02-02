from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

REGIME_NAMES = ["STRONG_BULL", "WEAK_BULL", "SIDEWAYS", "WEAK_BEAR", "STRONG_BEAR"]

@dataclass(frozen=True)
class RegimeOutput:
    per_asset: dict[str, int]  # 0..4
    portfolio_regime: int      # 0..4
    portfolio_score: float

def classify_asset_regime(
    z_t: float,
    vol_t: float,
    z_hist: pd.Series,
    vol_hist: pd.Series,
    q_levels: tuple[float, float, float, float],
    strong_bull_vol_quantile: float,
) -> int:
    """Quantile-based thresholds to avoid hard-coded scales.
    Output: 0..4 (strong bull..strong bear).
    """
    # require enough history
    if len(z_hist) < 50:
        return 2  # default sideways early

    zq = [float(z_hist.quantile(q)) for q in q_levels]
    vq = float(vol_hist.quantile(strong_bull_vol_quantile))

    # strong bull: very high trend AND not-too-high vol
    if z_t >= zq[3] and vol_t <= vq:
        return 0
    if z_t >= zq[2]:
        return 1
    if z_t >= zq[1]:
        return 2
    if z_t >= zq[0]:
        return 3
    return 4

def aggregate_portfolio_regime(per_asset: dict[str, int]) -> tuple[int, float]:
    # numeric score average (0 bullish ... 4 bearish)
    vals = np.array(list(per_asset.values()), dtype=float)
    score = float(vals.mean()) if len(vals) else 2.0
    # round to nearest regime
    reg = int(np.clip(int(round(score)), 0, 4))
    return reg, score

def detect_regimes(
    date: pd.Timestamp,
    trend_z: pd.Series,
    vol: pd.Series,
    lookback: int,
    q_levels: tuple[float, float, float, float],
    strong_bull_vol_quantile: float,
    assets: tuple[str, str, str] = ("BTC", "NIFTY", "GOLD"),
) -> RegimeOutput:
    per_asset: dict[str, int] = {}
    for a in assets:
        z_hist = trend_z[a].iloc[max(0, len(trend_z[a]) - lookback):]
        v_hist = vol[a].iloc[max(0, len(vol[a]) - lookback):]
        reg = classify_asset_regime(
            z_t=float(trend_z[a].loc[date]),
            vol_t=float(vol[a].loc[date]),
            z_hist=z_hist.loc[:date].dropna(),
            vol_hist=v_hist.loc[:date].dropna(),
            q_levels=q_levels,
            strong_bull_vol_quantile=strong_bull_vol_quantile,
        )
        per_asset[a] = reg

    preg, score = aggregate_portfolio_regime(per_asset)
    return RegimeOutput(per_asset=per_asset, portfolio_regime=preg, portfolio_score=score)
