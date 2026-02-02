from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class RebalanceDecision:
    do_rebalance: bool
    reason: str
    l1_drift: float

def decide_rebalance(
    current_w: pd.Series,
    target_w: pd.Series,
    last_rebalance_date: pd.Timestamp,
    today: pd.Timestamp,
    drift_trigger: float,
    min_days_between: int,
    min_drift_after_min_days: float,
    regime_changed: bool,
) -> RebalanceDecision:
    target = target_w.reindex(current_w.index).fillna(0.0)
    l1 = float(np.abs(target - current_w).sum())

    if regime_changed:
        return RebalanceDecision(True, "regime_change", l1)

    if l1 >= drift_trigger:
        return RebalanceDecision(True, "drift>=trigger", l1)

    days_since = (today - last_rebalance_date).days if last_rebalance_date is not None else 9999
    if days_since >= min_days_between and l1 >= min_drift_after_min_days:
        return RebalanceDecision(True, "time+meaningful_drift", l1)

    return RebalanceDecision(False, "hold", l1)

def apply_transaction_cost(equity: float, current_w: pd.Series, new_w: pd.Series, tc_bps: float) -> float:
    l1 = float((new_w.reindex(current_w.index).fillna(0.0) - current_w).abs().sum())
    tc = tc_bps / 10000.0
    return float(tc * equity * l1)
