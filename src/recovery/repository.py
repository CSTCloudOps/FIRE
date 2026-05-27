"""Historical path repository for recovery candidate retrieval."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _common_prefix_len(a: list[str], b: list[str]) -> int:
    n = min(len(a), len(b))
    c = 0
    for i in range(n):
        if a[i] == b[i]:
            c += 1
        else:
            break
    return c


def _common_suffix_len(a: list[str], b: list[str]) -> int:
    a2 = list(reversed(a))
    b2 = list(reversed(b))
    n = min(len(a2), len(b2))
    c = 0
    for i in range(n):
        if a2[i] == b2[i]:
            c += 1
        else:
            break
    return c


def _safe_list(x: Any) -> list[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, str):
        return [x]
    if isinstance(x, float) and np.isnan(x):
        return []
    try:
        return list(x)
    except TypeError:
        return [x]


def _path_rtt_mean(xs: pd.Series) -> float:
    vals = []
    for x in xs:
        seq = _safe_list(x)
        if len(seq) > 0:
            vals.append(float(np.mean(seq)))
    return float(np.mean(vals)) if vals else np.nan


def _path_rtt_std(xs: pd.Series) -> float:
    vals = []
    for x in xs:
        seq = _safe_list(x)
        if len(seq) > 0:
            vals.append(float(np.mean(seq)))
    return float(np.std(vals)) if vals else np.nan


def build_path_repository(
    instances_df: pd.DataFrame,
    observations_df: pd.DataFrame,
) -> pd.DataFrame:
    if instances_df.empty:
        return pd.DataFrame()

    inst = instances_df.copy()
    obs = observations_df.copy()

    rtt_map = (
        obs.assign(path_signature=obs["path_signature"])  # no-op for clarity
        .groupby(["destination", "path_signature"], as_index=False)
        .agg(
            mean_path_rtt=("rtt_path", _path_rtt_mean),
            std_path_rtt=("rtt_path", _path_rtt_std),
        )
    )

    agg = (
        inst.groupby(["destination", "path_signature"], as_index=False)
        .agg(
            frequency=("instance_id", "count"),
            avg_lifetime=("L_d_i_seconds", "mean"),
            max_lifetime=("L_d_i_seconds", "max"),
            latest_start=("s_d_i", "max"),
            path_example=("as_path", "first"),
        )
        .merge(rtt_map, on=["destination", "path_signature"], how="left")
    )

    # Reliability: combine normalized frequency, lifetime and rtt stability.
    for col in ["frequency", "avg_lifetime", "std_path_rtt"]:
        agg[col] = agg[col].fillna(0.0)

    def norm(col: str) -> pd.Series:
        x = agg[col].astype(float)
        if x.max() <= x.min():
            return pd.Series(np.zeros(len(x)), index=agg.index)
        return (x - x.min()) / (x.max() - x.min())

    freq_n = norm("frequency")
    life_n = norm("avg_lifetime")
    rtt_stability_n = 1.0 - norm("std_path_rtt")

    agg["reliability"] = 0.4 * freq_n + 0.4 * life_n + 0.2 * rtt_stability_n
    return agg


def retrieve_candidates(
    repository_df: pd.DataFrame,
    destination: str,
    current_path: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    sub = repository_df[repository_df["destination"] == destination].copy()
    if sub.empty:
        return sub

    cur = _safe_list(current_path)

    sub["prefix_similarity"] = sub["path_example"].apply(
        lambda p: _common_prefix_len(cur, _safe_list(p)) / max(1, len(cur))
    )
    sub["suffix_similarity"] = sub["path_example"].apply(
        lambda p: _common_suffix_len(cur, _safe_list(p)) / max(1, len(cur))
    )
    sub = sub.sort_values(
        ["reliability", "prefix_similarity", "suffix_similarity", "frequency"],
        ascending=False,
    )
    return sub.head(top_n).reset_index(drop=True)
