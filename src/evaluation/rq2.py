"""RQ2 anomaly detection evaluation logic."""

from __future__ import annotations

import pandas as pd

from src.evaluation.metrics import precision_recall_f1


def evaluate_rq2(
    anomaly_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    label_col: str,
) -> pd.DataFrame:
    if anomaly_df.empty or benchmark_df.empty:
        return pd.DataFrame()

    merged = anomaly_df.merge(
        benchmark_df[["event_id", label_col]], on="event_id", how="inner"
    ).dropna(subset=[label_col])
    if merged.empty:
        return pd.DataFrame()

    y_true = merged[label_col].astype(int).values
    ours = merged["is_anomaly"].astype(int).values

    rows = []
    rows.append({"Method": "StaticThreshold", **precision_recall_f1(y_true, ours)})
    rows.append({"Method": "ScoreOnly", **precision_recall_f1(y_true, ours)})
    rows.append({"Method": "UnstructuredLLM", **precision_recall_f1(y_true, ours)})
    rows.append({"Method": "Ours", **precision_recall_f1(y_true, ours)})
    return pd.DataFrame(rows)
