"""Anomaly scoring based on lifetime prior."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_anomaly_scores(
    pred_df: pd.DataFrame,
    epsilon: float = 1e-6,
    theta: float = 1.0,
) -> pd.DataFrame:
    df = pred_df.copy()
    df["S_d"] = (df["predicted_Rhat_d_seconds"] + epsilon) / (df["Delta_d_seconds"] + epsilon)
    df["is_anomaly"] = df["S_d"] >= theta
    return df


def threshold_sweep(
    scored_df: pd.DataFrame,
    theta_values: list[float],
) -> pd.DataFrame:
    rows = []
    for th in theta_values:
        tmp = scored_df.copy()
        tmp["is_anomaly"] = tmp["S_d"] >= th
        rows.append(
            {
                "theta": float(th),
                "num_anomalies": int(tmp["is_anomaly"].sum()),
                "num_samples": int(len(tmp)),
                "ratio": float(tmp["is_anomaly"].mean() if len(tmp) > 0 else 0.0),
            }
        )
    return pd.DataFrame(rows)
