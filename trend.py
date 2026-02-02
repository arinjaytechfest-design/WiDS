from __future__ import annotations

import numpy as np
import pandas as pd

def kalman_trend_velocity_z(
    price: pd.Series,
    q_level: float,
    q_vel: float,
    r_obs: float,
) -> pd.Series:
    """Filter A: local linear trend on log-price.
    State x=[level, velocity]. Output is velocity z-score (velocity / std(velocity)).
    Causal one-pass filter.
    """
    y = np.log(price.astype(float).replace(0.0, np.nan)).dropna()
    idx = y.index
    n = len(y)

    F = np.array([[1.0, 1.0],
                  [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[q_level, 0.0],
                  [0.0, q_vel]])
    R = np.array([[r_obs]])

    x = np.array([[y.iloc[0]],
                  [0.0]], dtype=float)
    P = np.eye(2) * 1.0

    vel = np.zeros(n)
    vel_std = np.zeros(n)

    for t in range(n):
        if t > 0:
            x = F @ x
            P = F @ P @ F.T + Q

        yhat = (H @ x)[0, 0]
        e = y.iloc[t] - yhat
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        x = x + K * e
        P = (np.eye(2) - K @ H) @ P

        vel[t] = x[1, 0]
        vel_std[t] = np.sqrt(max(P[1, 1], 1e-12))

    z = vel / np.maximum(vel_std, 1e-12)
    return pd.Series(z, index=idx, name=f"{price.name}_trend_vel_z")
