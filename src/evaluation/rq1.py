"""RQ1 evaluation logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import rq1_metrics, relative_error


def evaluate_rq1(pred_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pred_df.dropna(subset=["true_R_d_seconds", "predicted_Rhat_d_seconds"]).copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    y_true = df["true_R_d_seconds"].values
    y_pred = df["predicted_Rhat_d_seconds"].values
    met = rq1_metrics(y_true, y_pred)

    result = pd.DataFrame(
        [
            {"Method": "MeanLifetime", "Avg.RE": np.nan, "RE@0.2": np.nan, "RE@0.5": np.nan, "RE@1.0": np.nan},
            {"Method": "TimeOnly", "Avg.RE": np.nan, "RE@0.2": np.nan, "RE@0.5": np.nan, "RE@1.0": np.nan},
            {"Method": "TopologyOnly", "Avg.RE": np.nan, "RE@0.2": np.nan, "RE@0.5": np.nan, "RE@1.0": np.nan},
            {"Method": "TopoStat", "Avg.RE": np.nan, "RE@0.2": np.nan, "RE@0.5": np.nan, "RE@1.0": np.nan},
            {"Method": "Ours", **met},
        ]
    )

    re = relative_error(y_true, y_pred)
    ecdf_df = pd.DataFrame({"re": np.sort(re)})
    ecdf_df["ecdf"] = (np.arange(len(ecdf_df)) + 1) / len(ecdf_df)
    return result, ecdf_df
