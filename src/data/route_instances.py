"""Route instance segmentation and lifetime label generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data.path_cleaner import path_signature


@dataclass
class InstanceRecord:
    destination: str
    instance_id: str
    s_d_i: pd.Timestamp
    e_d_i: pd.Timestamp | None
    censored: bool
    L_d_i_seconds: float | None
    L_d_i_cycles: int | None
    as_path: list[str]
    path_signature: str
    num_observations: int


def segment_route_instances(observations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split path sequences into route instances I_{d,i} and enrich observations.

    Returns:
    - enriched observations with A_d and R_d labels
    - instance dataframe
    """
    if observations.empty:
        return observations.copy(), pd.DataFrame()

    obs = observations.sort_values(["destination", "timestamp_utc"]).copy()
    obs["path_signature"] = obs["as_path"].apply(path_signature)

    enriched_rows: list[dict[str, Any]] = []
    instance_rows: list[dict[str, Any]] = []

    for destination, grp in obs.groupby("destination", sort=False):
        grp = grp.sort_values("timestamp_utc").reset_index(drop=True)
        if grp.empty:
            continue

        current_path = grp.loc[0, "as_path"]
        current_sig = grp.loc[0, "path_signature"]
        instance_start_idx = 0
        instance_idx = 0

        for i in range(1, len(grp) + 1):
            boundary = i == len(grp) or grp.loc[i, "path_signature"] != current_sig
            if not boundary:
                continue

            sub = grp.iloc[instance_start_idx:i].copy()
            s_ts = sub["timestamp_utc"].iloc[0]
            e_ts = grp.loc[i, "timestamp_utc"] if i < len(grp) else None
            censored = e_ts is None

            if e_ts is not None:
                lifetime_seconds = float((e_ts - s_ts).total_seconds())
                lifetime_cycles = int(sub["cycle_order"].max() - sub["cycle_order"].min() + 1)
            else:
                lifetime_seconds = None
                lifetime_cycles = None

            instance_id = f"{destination}__{instance_idx}"
            instance_rows.append(
                {
                    "destination": destination,
                    "instance_id": instance_id,
                    "s_d_i": s_ts,
                    "e_d_i": e_ts,
                    "censored": censored,
                    "L_d_i_seconds": lifetime_seconds,
                    "L_d_i_cycles": lifetime_cycles,
                    "as_path": current_path,
                    "path_signature": current_sig,
                    "num_observations": int(len(sub)),
                }
            )

            for _, row in sub.iterrows():
                ts = row["timestamp_utc"]
                A_d_seconds = float((ts - s_ts).total_seconds())
                R_d_seconds = float((e_ts - ts).total_seconds()) if e_ts is not None else np.nan
                enriched = row.to_dict()
                enriched.update(
                    {
                        "instance_id": instance_id,
                        "s_d_i": s_ts,
                        "e_d_i": e_ts,
                        "A_d_seconds": A_d_seconds,
                        "R_d_seconds": R_d_seconds,
                        "censored": censored,
                        "L_d_i_seconds": lifetime_seconds,
                        "L_d_i_cycles": lifetime_cycles,
                    }
                )
                enriched_rows.append(enriched)

            if i < len(grp):
                instance_idx += 1
                instance_start_idx = i
                current_path = grp.loc[i, "as_path"]
                current_sig = grp.loc[i, "path_signature"]

    enriched_df = pd.DataFrame(enriched_rows).sort_values(
        ["timestamp_utc", "destination"]
    )
    instances_df = pd.DataFrame(instance_rows).sort_values(["destination", "s_d_i"])

    enriched_df = attach_delta_to_next_change(enriched_df)
    return enriched_df.reset_index(drop=True), instances_df.reset_index(drop=True)


def attach_delta_to_next_change(observations: pd.DataFrame) -> pd.DataFrame:
    """Compute Delta_d(t): time to next path change."""
    if observations.empty:
        return observations

    obs = observations.sort_values(["destination", "timestamp_utc"]).copy()
    obs["Delta_d_seconds"] = np.nan

    for destination, grp in obs.groupby("destination", sort=False):
        idxs = grp.index.to_list()
        sigs = grp["path_signature"].tolist()
        ts = grp["timestamp_utc"].tolist()
        n = len(idxs)
        next_change_idx: int | None = None
        delta_local = [np.nan] * n

        # Reverse scan in O(n): track nearest future index where path signature changes.
        for i in range(n - 2, -1, -1):
            if sigs[i + 1] != sigs[i]:
                next_change_idx = i + 1
            if next_change_idx is not None:
                delta_local[i] = float((ts[next_change_idx] - ts[i]).total_seconds())

        for i, idx in enumerate(idxs):
            obs.at[idx, "Delta_d_seconds"] = delta_local[i]

    return obs
