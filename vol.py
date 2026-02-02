from __future__ import annotations

import numpy as np
import pandas as pd


def kalman_volatility(
    returns: pd.Series,
    q_var: float,
    r_var: float,
    annualize: int = 252,
) -> pd.Series:
    """Filter B: scalar Kalman filter on squared returns as a noisy variance proxy.
    State is latent variance. Output is annualized volatility estimate.
    """
    r2 = (returns.astype(float).values ** 2)
    idx = returns.index

    x = float(r2[0])  # variance estimate
    P = 1.0

    vol = np.zeros(len(r2))
    for t in range(len(r2)):
        # predict
        P = P + q_var

        # update
        K = P / (P + r_var)
        x = x + K * (float(r2[t]) - x)
        P = (1.0 - K) * P

        vol[t] = np.sqrt(max(x, 1e-12)) * np.sqrt(float(annualize))

    return pd.Series(vol, index=idx, name=f"{returns.name}_kf_vol")
