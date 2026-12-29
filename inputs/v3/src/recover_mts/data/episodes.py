from __future__ import annotations
import numpy as np
import pandas as pd

def generate_episode(backend, seed, fault_id, severity, onset, horizon=60, alarm_delay=2):
    x = backend.reset(seed=seed, fault_id=fault_id, severity=severity, onset=onset)
    rows = []
    alarm_t = onset + alarm_delay
    for t in range(horizon):
        # benign exploratory control after alarm, clipped by backend
        if t < alarm_t:
            u = backend.spec.nominal_action.copy()
        else:
            rng = np.random.default_rng(seed * 1000 + t)
            target = rng.uniform(backend.spec.action_low, backend.spec.action_high)
            u = 0.8 * backend.prev_u + 0.2 * target if hasattr(backend, "prev_u") else target
        xn, safe, info = backend.step(u)
        rows.append({
            "episode_id": seed,
            "t": t,
            "fault_id": int(fault_id),
            "severity": float(severity),
            "onset": int(onset),
            "alarm_t": int(alarm_t),
            "safe": bool(safe),
            "x": x.astype(float).tolist(),
            "u": np.asarray(info["u_applied"], dtype=float).tolist(),
            "x_next": xn.astype(float).tolist(),
        })
        x = xn
    return pd.DataFrame(rows)

def flatten_episode_frame(df):
    if len(df) == 0:
        return df
    d = len(df.iloc[0]["x"])
    m = len(df.iloc[0]["u"])
    out = df.drop(columns=["x","u","x_next"]).copy()
    X = np.vstack(df["x"].to_numpy())
    U = np.vstack(df["u"].to_numpy())
    Y = np.vstack(df["x_next"].to_numpy())
    for j in range(d):
        out[f"x{j}"] = X[:,j]
        out[f"y{j}"] = Y[:,j]
    for j in range(m):
        out[f"u{j}"] = U[:,j]
    return out
