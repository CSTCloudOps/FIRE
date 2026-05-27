"""Feature construction for predictive lifetime modeling."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd


def _collect_embed_cols(df: pd.DataFrame, prefixes: tuple[str, ...]) -> list[str]:
    return [c for c in df.columns if any(c.startswith(p) for p in prefixes)]


def _mean_pool_path_embeddings(
    path_nodes: list[str],
    node_map: dict[str, np.ndarray],
    dim: int,
) -> np.ndarray:
    vecs = [node_map[n] for n in path_nodes if n in node_map]
    if not vecs:
        return np.zeros(dim, dtype=float)
    return np.mean(np.vstack(vecs), axis=0)


def build_feature_table(
    observations_df: pd.DataFrame,
    instances_df: pd.DataFrame,
    node_embeddings_df: pd.DataFrame,
    stats_window: int = 12,
    censorship_strategy: str = "filter",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build x_d(t) and target R_d(t) table.

    Returns:
    - training/inference feature table
    - lower-bound table (for censored samples when strategy='lower_bound')
    """
    if observations_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    obs = observations_df.sort_values(["destination", "timestamp_utc"]).copy()

    emb_cols = _collect_embed_cols(node_embeddings_df, ("h_", "z_"))
    if not emb_cols:
        raise ValueError("node_embeddings_df must include h_* and/or z_* columns")

    embed_dim = len(emb_cols)
    node_embed_map: dict[tuple[int, str], np.ndarray] = {}
    for _, r in node_embeddings_df.iterrows():
        key = (int(r["cycle_order"]), r["node"])
        node_embed_map[key] = np.array([r[c] for c in emb_cols], dtype=float)

    completed_instances = instances_df[instances_df["censored"] == False].copy()  # noqa: E712
    completed_instances = completed_instances.sort_values(["destination", "e_d_i"])

    completed_by_dest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, r in completed_instances.iterrows():
        completed_by_dest[r["destination"]].append(
            {
                "e_d_i": r["e_d_i"],
                "L_d_i_seconds": float(r["L_d_i_seconds"]),
            }
        )

    rows: list[dict[str, Any]] = []
    lower_bound_rows: list[dict[str, Any]] = []

    for destination, grp in obs.groupby("destination", sort=False):
        grp = grp.sort_values("timestamp_utc")
        hist_changes: deque[int] = deque(maxlen=stats_window)
        hist_lifetimes: deque[float] = deque(maxlen=stats_window)
        prev_sig = None

        completed = completed_by_dest.get(destination, [])
        completed_idx = 0
        completed_seen: list[float] = []

        for _, row in grp.iterrows():
            ts = row["timestamp_utc"]
            co = int(row["cycle_order"])

            while completed_idx < len(completed) and completed[completed_idx]["e_d_i"] <= ts:
                life = completed[completed_idx]["L_d_i_seconds"]
                completed_seen.append(life)
                hist_lifetimes.append(life)
                completed_idx += 1

            cur_sig = row["path_signature"]
            changed = 0 if prev_sig is None else int(cur_sig != prev_sig)
            hist_changes.append(changed)
            prev_sig = cur_sig

            path_nodes = row["as_path"]
            node_map = {
                n: node_embed_map[(co, n)]
                for n in path_nodes
                if (co, n) in node_embed_map
            }
            g_vec = _mean_pool_path_embeddings(path_nodes, node_map, embed_dim)

            max_life = float(np.max(completed_seen)) if completed_seen else 0.0
            min_life = float(np.min(completed_seen)) if completed_seen else 0.0
            avg_life = float(np.mean(completed_seen)) if completed_seen else 0.0
            std_life = float(np.std(completed_seen)) if completed_seen else 0.0
            A_d = float(row.get("A_d_seconds", np.nan))
            change_freq = float(np.sum(hist_changes) / max(1, len(hist_changes)))
            life_vol = float(np.std(hist_lifetimes)) if hist_lifetimes else 0.0

            base = {
                "destination": destination,
                "timestamp_utc": ts,
                "cycle_order": co,
                "instance_id": row["instance_id"],
                "path_signature": cur_sig,
                "A_d_seconds": A_d,
                "Delta_d_seconds": row.get("Delta_d_seconds", np.nan),
                "R_d_seconds": row.get("R_d_seconds", np.nan),
                "censored": bool(row.get("censored", False)),
                "path_length": len(path_nodes),
                "max_lifetime": max_life,
                "min_lifetime": min_life,
                "avg_lifetime": avg_life,
                "std_lifetime": std_life,
                "change_frequency_window": change_freq,
                "lifetime_volatility_window": life_vol,
            }
            for i, v in enumerate(g_vec):
                base[f"g_{i}"] = float(v)

            rows.append(base)

            if bool(row.get("censored", False)) and censorship_strategy == "lower_bound":
                lb = dict(base)
                lb["lower_bound_R_d_seconds"] = float(row.get("A_d_seconds", 0.0))
                lower_bound_rows.append(lb)

    feature_df = pd.DataFrame(rows).sort_values(["timestamp_utc", "destination"])
    lower_bound_df = pd.DataFrame(lower_bound_rows)

    if censorship_strategy == "filter":
        train_df = feature_df[feature_df["censored"] == False].copy()  # noqa: E712
    elif censorship_strategy == "lower_bound":
        train_df = feature_df[feature_df["censored"] == False].copy()  # noqa: E712
    else:
        raise ValueError(f"Unknown censorship_strategy: {censorship_strategy}")

    train_df = train_df.dropna(subset=["R_d_seconds"])
    return train_df.reset_index(drop=True), lower_bound_df.reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    blocked = {
        "destination",
        "timestamp_utc",
        "cycle_order",
        "instance_id",
        "path_signature",
        "R_d_seconds",
        "Delta_d_seconds",
        "censored",
    }
    return [c for c in df.columns if c not in blocked]
