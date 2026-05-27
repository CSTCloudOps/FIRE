"""Inference helpers for lifetime prediction."""

from __future__ import annotations

import pandas as pd

from src.lifetime.model import predict_remaining_lifetime


def run_lifetime_inference(
    model,
    feature_df: pd.DataFrame,
    feature_cols: list[str],
    aux: dict | None = None,
) -> pd.DataFrame:
    return predict_remaining_lifetime(model, feature_df, feature_cols, aux=aux)
