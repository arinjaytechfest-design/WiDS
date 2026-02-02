from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class Universe:
    start: str = "2015-01-01"
    end: str = "2024-12-31"
    # Default Yahoo Finance tickers (you can override in CLI)
    btc: str = "BTC-USD"
    nifty: str = "^NSEI"
    gold: str = "GC=F"  # proxy; replace with your preferred gold series if needed
    price_field: str = "Adj Close"

@dataclass(frozen=True)
class KalmanTrendCfg:
    # Local linear trend on log-price, state=[level, velocity]
    q_level: float = 1e-5
    q_vel: float = 1e-6
    r_obs: float = 1e-3

@dataclass(frozen=True)
class KalmanVolCfg:
    # Scalar Kalman on squared returns (variance proxy)
    q_var: float = 1e-5
    r_var: float = 1e-3
    annualize: int = 252

@dataclass(frozen=True)
class CorrelationCfg:
    lookback: int = 60

@dataclass(frozen=True)
class RegimeCfg:
    # 5 regimes by quantiles on trend z (and a mild vol condition for strong bull)
    lookback: int = 252
    # trend z quantile cutoffs: 20/40/60/80
    q_levels: tuple[float, float, float, float] = (0.2, 0.4, 0.6, 0.8)
    strong_bull_vol_quantile: float = 0.6  # require vol <= this quantile for "strong bull"

@dataclass(frozen=True)
class RebalanceCfg:
    exec_lag_days: int = 1
    tc_bps: float = 10.0     # 0.1% transaction cost on L1 turnover
    drift_trigger: float = 0.10  # rebalance if sum|w_target - w_current| >= 10%
    min_days_between: int = 5
    min_drift_after_min_days: float = 0.03  # "meaningful drift" after 5+ days

@dataclass(frozen=True)
class AllocCfg:
    # Fixed regime->weights table (risk-on/risk-off gradient)
    # These are editable; must sum <= 1.0 (cash is residual).
    strong_bull: tuple[float, float, float] = (0.35, 0.45, 0.15) # BTC, NIFTY, GOLD
    weak_bull:   tuple[float, float, float] = (0.25, 0.40, 0.20)
    sideways:    tuple[float, float, float] = (0.15, 0.30, 0.25)
    weak_bear:   tuple[float, float, float] = (0.05, 0.20, 0.35)
    strong_bear: tuple[float, float, float] = (0.00, 0.05, 0.45)

@dataclass(frozen=True)
class SplitCfg:
    split1_start: str = "2020-01-01"
    split2_start: str = "2022-01-01"

@dataclass(frozen=True)
class RunCfg:
    universe: Universe = Universe()
    trend: KalmanTrendCfg = KalmanTrendCfg()
    vol: KalmanVolCfg = KalmanVolCfg()
    corr: CorrelationCfg = CorrelationCfg()
    regime: RegimeCfg = RegimeCfg()
    rebalance: RebalanceCfg = RebalanceCfg()
    alloc: AllocCfg = AllocCfg()
    split: SplitCfg = SplitCfg()
