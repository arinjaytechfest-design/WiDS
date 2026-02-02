from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from kalman.trend import kalman_trend_velocity_z
from kalman.vol import kalman_volatility
from kalman.corr import rolling_corr_mats, avg_offdiag_corr

from strategy.regime import detect_regimes, REGIME_NAMES
from strategy.allocator import allocate_fixed_table
from strategy.rebalance import decide_rebalance, apply_transaction_cost


@dataclass(frozen=True)
class Result:
    equity: pd.Series
    daily_ret: pd.Series
    weights: pd.DataFrame
    costs: pd.Series
    meta: pd.DataFrame

def run_backtest(
    prices: pd.DataFrame,  # columns: BTC,NIFTY,GOLD
    trend_cfg: dict,
    vol_cfg: dict,
    corr_lookback: int,
    regime_cfg: dict,
    alloc_table: dict,
    reb_cfg: dict,
) -> Result:
    idx = prices.index
    rets = prices.pct_change().fillna(0.0)

    # Filter A: trend velocity z (per asset)
    trend_z = {}
    for a in prices.columns:
        trend_z[a] = kalman_trend_velocity_z(prices[a], **trend_cfg).reindex(idx).ffill().bfill()
    trend_z = pd.DataFrame(trend_z, index=idx)

    # Filter B: volatility via Kalman on squared returns
    vol = {}
    for a in prices.columns:
        vol[a] = kalman_volatility(rets[a], **vol_cfg).reindex(idx).ffill().bfill()
    vol = pd.DataFrame(vol, index=idx)

    # Filter C: rolling correlation matrix (used for diagnostics + optional regime sanity)
    corr_mats = rolling_corr_mats(rets[prices.columns], lookback=corr_lookback)

    # state
    assets = ["BTC", "NIFTY", "GOLD", "CASH"]
    w_current = pd.Series({"BTC": 0.0, "NIFTY": 0.0, "GOLD": 0.0, "CASH": 1.0})
    last_reb_date = idx[0]
    last_regime = 2  # start sideways
    scheduled: dict[pd.Timestamp, pd.Series] = {}

    equity = pd.Series(np.nan, index=idx, name="equity")
    daily_ret = pd.Series(0.0, index=idx, name="daily_ret")
    costs = pd.Series(0.0, index=idx, name="costs")
    weights = pd.DataFrame(0.0, index=idx, columns=assets)
    meta_rows = []

    equity.iloc[0] = 1.0
    weights.iloc[0] = w_current

    for t in range(1, len(idx)):
        date = idx[t]
        prev = idx[t-1]

        # 1) execute any scheduled rebalance today
        if date in scheduled:
            w_new = scheduled.pop(date)
            tc = apply_transaction_cost(float(equity.loc[prev]), w_current, w_new, tc_bps=reb_cfg["tc_bps"])
            w_current = w_new
            costs.loc[date] = tc
            last_reb_date = date

        # 2) realize portfolio return over prev->date using holdings in place
        r = float((w_current[["BTC","NIFTY","GOLD"]] * rets.loc[date, ["BTC","NIFTY","GOLD"]]).sum())
        daily_ret.loc[date] = r
        equity.loc[date] = float(equity.loc[prev] * (1.0 + r) - costs.loc[date])
        weights.loc[date] = w_current

        # 3) decide regime and target weights using info up to date (causal)
        regimes = detect_regimes(
            date=date,
            trend_z=trend_z.to_dict(orient="series"),
            vol=vol.to_dict(orient="series"),
            lookback=regime_cfg["lookback"],
            q_levels=regime_cfg["q_levels"],
            strong_bull_vol_quantile=regime_cfg["strong_bull_vol_quantile"],
            assets=("BTC","NIFTY","GOLD"),
        )
        port_reg = regimes.portfolio_regime
        target = allocate_fixed_table(port_reg, alloc_table).weights.reindex(assets).fillna(0.0)

        # rebalance decision (regime change / drift / time+drift)
        dec = decide_rebalance(
            current_w=w_current,
            target_w=target,
            last_rebalance_date=last_reb_date,
            today=date,
            drift_trigger=reb_cfg["drift_trigger"],
            min_days_between=reb_cfg["min_days_between"],
            min_drift_after_min_days=reb_cfg["min_drift_after_min_days"],
            regime_changed=(port_reg != last_regime),
        )

        # schedule execution for t+lag
        exec_idx = t + int(reb_cfg["exec_lag_days"])
        if dec.do_rebalance and exec_idx < len(idx):
            scheduled[idx[exec_idx]] = target
            last_regime = port_reg

        # diagnostics: average correlation (risky assets)
        cm = corr_mats.get(date, None)
        avg_corr = avg_offdiag_corr(cm) if cm is not None else float(rets.iloc[max(0,t-corr_lookback):t].corr().stack().mean())

        meta_rows.append({
            "date": date,
            "portfolio_regime": port_reg,
            "portfolio_regime_name": REGIME_NAMES[port_reg],
            "portfolio_regime_score": regimes.portfolio_score,
            "btc_regime": regimes.per_asset["BTC"],
            "nifty_regime": regimes.per_asset["NIFTY"],
            "gold_regime": regimes.per_asset["GOLD"],
            "avg_corr": avg_corr,
            "rebalance": dec.do_rebalance,
            "rebalance_reason": dec.reason,
            "l1_drift": dec.l1_drift,
        })

    meta = pd.DataFrame(meta_rows).set_index("date")
    return Result(equity=equity, daily_ret=daily_ret, weights=weights, costs=costs, meta=meta)
