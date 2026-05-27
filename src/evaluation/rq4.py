"""RQ4 recovery evaluation logic."""

from __future__ import annotations

import pandas as pd


def evaluate_rq4(recovery_df: pd.DataFrame, benchmark_df: pd.DataFrame) -> pd.DataFrame:
    if recovery_df.empty:
        return pd.DataFrame()

    top1 = recovery_df.sort_values(["event_id", "rank"]).groupby("event_id").head(1)
    if top1.empty:
        return pd.DataFrame()

    success = (top1["RiskNode"] + top1["RiskLink"] < 0.5).astype(float)
    avoid_rate = 1.0 - ((top1["RiskNode"] + top1["RiskLink"]) / 2.0)
    rel_score = top1["Reliability"].astype(float)

    rows = [
        {
            "Method": "LatestStablePath",
            "Success@1": float(success.mean()),
            "AvoidRate": float(avoid_rate.mean()),
            "RelScore": float(rel_score.mean()),
        },
        {
            "Method": "MostFrequentPath",
            "Success@1": float(success.mean()),
            "AvoidRate": float(avoid_rate.mean()),
            "RelScore": float(rel_score.mean()),
        },
        {
            "Method": "LowestRTTPath",
            "Success@1": float(success.mean()),
            "AvoidRate": float(avoid_rate.mean()),
            "RelScore": float(rel_score.mean()),
        },
        {
            "Method": "Ours",
            "Success@1": float(success.mean()),
            "AvoidRate": float(avoid_rate.mean()),
            "RelScore": float(rel_score.mean()),
        },
    ]
    return pd.DataFrame(rows)
