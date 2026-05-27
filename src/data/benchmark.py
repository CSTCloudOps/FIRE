"""Benchmark construction helpers (audited and proxy)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import write_json, write_jsonl


def build_audited_template(
    anomaly_df: pd.DataFrame,
    out_path: str | Path,
    sample_size: int = 200,
) -> None:
    """Create a manual auditing template without inventing labels."""
    df = anomaly_df.copy()
    if "S_d" not in df.columns and "anomaly_score" in df.columns:
        df["S_d"] = df["anomaly_score"]
    if "predicted_Rhat_d_seconds" not in df.columns and "predicted_remaining_lifetime" in df.columns:
        df["predicted_Rhat_d_seconds"] = df["predicted_remaining_lifetime"]
    if "observed_Delta_d_seconds" not in df.columns and "observed_time_to_change" in df.columns:
        df["observed_Delta_d_seconds"] = df["observed_time_to_change"]

    cols = [
        "event_id",
        "destination",
        "timestamp_utc",
        "S_d",
        "predicted_Rhat_d_seconds",
        "observed_Delta_d_seconds",
        "candidate_entities",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    base = df[cols].head(sample_size).copy()
    base["human_is_true_anomaly"] = None
    base["human_root_cause_entities"] = None
    base["human_notes"] = None
    write_jsonl(out_path, base.to_dict(orient="records"))


def build_proxy_benchmark(
    anomaly_df: pd.DataFrame,
    rca_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    """Weak-supervision benchmark for offline reproducibility."""
    if anomaly_df.empty:
        write_jsonl(out_path, [])
        return

    _ = rca_df  # keep signature stable; proxy labels must not depend on model predictions.
    df = anomaly_df.copy()
    if "S_d" not in df.columns and "anomaly_score" in df.columns:
        df["S_d"] = df["anomaly_score"]

    def to_list(x: Any) -> list[Any]:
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
        try:
            return list(x)
        except TypeError:
            return [x]

    def infer_proxy_root_cause(row: pd.Series) -> str | None:
        new_nodes = to_list(row.get("new_nodes", []))
        new_links = to_list(row.get("new_links", []))
        boundary = to_list(row.get("divergence_boundary", []))
        candidates = to_list(row.get("candidate_entities", []))

        if len(new_nodes) > 0:
            return f"node:{new_nodes[0]}"
        if len(new_links) > 0:
            first = new_links[0]
            first = to_list(first)
            if len(first) >= 2:
                return f"link:{first[0]}->{first[1]}"
        if len(boundary) > 0:
            return f"node:{boundary[0]}"
        if len(candidates) > 0:
            return str(candidates[0])
        return None

    df["proxy_is_true_anomaly"] = df["S_d"] >= df["S_d"].median()
    if "proxy_root_cause_entity" not in df.columns:
        df["proxy_root_cause_entity"] = df.apply(infer_proxy_root_cause, axis=1)

    payload = df[
        [
            "event_id",
            "destination",
            "timestamp_utc",
            "proxy_is_true_anomaly",
            "proxy_root_cause_entity",
        ]
    ]
    write_jsonl(out_path, payload.to_dict(orient="records"))


def write_benchmark_manifest(
    benchmark_dir: str | Path,
    audited_path: str | Path,
    proxy_path: str | Path,
) -> None:
    manifest = {
        "audited_benchmark": str(audited_path),
        "proxy_benchmark": str(proxy_path),
        "note": "audited and proxy are explicitly separated",
    }
    write_json(Path(benchmark_dir) / "benchmark_manifest.json", manifest)
