"""Recovery baseline policies."""

from __future__ import annotations

from typing import Any

import pandas as pd


def latest_stable_path(cands: pd.DataFrame) -> dict[str, Any] | None:
    if cands.empty:
        return None
    row = cands.sort_values("latest_start", ascending=False).iloc[0]
    return {
        "method": "LatestStablePath",
        "path_signature": row["path_signature"],
        "path": row["path_example"],
    }


def most_frequent_path(cands: pd.DataFrame) -> dict[str, Any] | None:
    if cands.empty:
        return None
    row = cands.sort_values("frequency", ascending=False).iloc[0]
    return {
        "method": "MostFrequentPath",
        "path_signature": row["path_signature"],
        "path": row["path_example"],
    }


def lowest_rtt_path(cands: pd.DataFrame) -> dict[str, Any] | None:
    if cands.empty:
        return None
    row = cands.sort_values("mean_path_rtt", ascending=True).iloc[0]
    return {
        "method": "LowestRTTPath",
        "path_signature": row["path_signature"],
        "path": row["path_example"],
    }


def run_all_baselines(cands: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for fn in [latest_stable_path, most_frequent_path, lowest_rtt_path]:
        r = fn(cands)
        if r is not None:
            out.append(r)
    return out
