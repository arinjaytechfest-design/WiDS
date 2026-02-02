from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from .regime import REGIME_NAMES

@dataclass(frozen=True)
class Allocation:
    weights: pd.Series
    regime: int
    regime_name: str

def weights_from_table(regime: int, table: dict[int, tuple[float, float, float]]) -> pd.Series:
    # returns weights for BTC, NIFTY, GOLD, CASH (residual)
    btc, nifty, gold = table[regime]
    cash = max(0.0, 1.0 - (btc + nifty + gold))
    return pd.Series({"BTC": btc, "NIFTY": nifty, "GOLD": gold, "CASH": cash}, name="weights")

def allocate_fixed_table(regime: int, table: dict[int, tuple[float, float, float]]) -> Allocation:
    w = weights_from_table(regime, table)
    return Allocation(weights=w, regime=regime, regime_name=REGIME_NAMES[regime])
