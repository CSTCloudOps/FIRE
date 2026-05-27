#!/usr/bin/env python3
"""Build route instances, topology snapshots, node embeddings, and lifetime features."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.route_instances import segment_route_instances
from src.data.topology import build_topology_snapshots
from src.graph.graphsage import GraphSAGEConfig, GraphSAGEStyleEncoder
from src.lifetime.features import build_feature_table
from src.temporal.encoder import TemporalEncoderConfig, TemporalSignalEncoder
from src.utils.config import load_config
from src.utils.io import ensure_dir, write_json, write_parquet
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


def _build_node_signal(observations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in observations.iterrows():
        co = int(r["cycle_order"])
        for x in r.get("asn_rtt_pairs", []):
            asn = x.get("asn")
            rtt = x.get("rtt_ms")
            if asn is None or rtt is None:
                continue
            rows.append({"cycle_order": co, "node": asn, "rtt_ms": float(rtt)})
    if not rows:
        return pd.DataFrame(columns=["cycle_order", "node", "rtt_ms"])

    df = pd.DataFrame(rows)
    df = df.groupby(["cycle_order", "node"], as_index=False)["rtt_ms"].mean()
    return df


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = proc_dir

    obs = pd.read_parquet(proc_dir / "observations.parquet")
    obs["timestamp_utc"] = pd.to_datetime(obs["timestamp_utc"], utc=True)
    print(f"[stage] loaded observations: {len(obs)} rows", flush=True)

    obs_enriched, instances = segment_route_instances(obs)
    print(
        f"[stage] segmented route instances: {len(instances)} instances, {len(obs_enriched)} enriched observations",
        flush=True,
    )

    edge_df, node_feat_df = build_topology_snapshots(
        obs_enriched,
        graph_window_cycles=int(cfg["dataset"]["graph_window_cycles"]),
    )
    print(
        f"[stage] topology snapshots ready: edges={len(edge_df)} node_features={len(node_feat_df)}",
        flush=True,
    )

    if node_feat_df.empty:
        raise RuntimeError("No topology node features generated.")

    # Keep only (cycle, node) actually observed in active paths to reduce encoder load.
    req_rows = []
    for _, r in obs_enriched[["cycle_order", "as_path"]].iterrows():
        co = int(r["cycle_order"])
        for n in r["as_path"]:
            req_rows.append({"cycle_order": co, "node": n})
    req_df = pd.DataFrame(req_rows).drop_duplicates()
    node_feat_df = node_feat_df.merge(req_df, on=["cycle_order", "node"], how="inner")
    edge_df = edge_df.merge(
        req_df.rename(columns={"node": "src"}),
        on=["cycle_order", "src"],
        how="inner",
    )
    edge_df = edge_df.merge(
        req_df.rename(columns={"node": "dst"}),
        on=["cycle_order", "dst"],
        how="inner",
    )
    print(
        f"[stage] filtered topology to observed path nodes: edges={len(edge_df)} node_features={len(node_feat_df)}",
        flush=True,
    )

    gs_cfg = GraphSAGEConfig(
        num_layers=int(cfg["graphsage"]["num_layers"]),
        embedding_dim=int(cfg["graphsage"]["embedding_dim"]),
        epochs=int(cfg["graphsage"]["epochs"]),
        random_state=int(cfg["project"]["seed"]),
        max_train_samples=int(cfg["graphsage"].get("max_train_samples", 200000)),
    )
    gs = GraphSAGEStyleEncoder(gs_cfg)
    graph_emb = gs.fit_transform(node_feat_df, edge_df)
    print(f"[stage] graph embeddings ready: {len(graph_emb)} rows", flush=True)

    node_signal = _build_node_signal(obs_enriched)
    te_cfg = TemporalEncoderConfig(
        mode=str(cfg["temporal_encoder"]["mode"]),
        fallback_mode=str(cfg["temporal_encoder"]["fallback_mode"]),
        history_len=int(cfg["temporal_encoder"]["history_len"]),
        d_model=int(cfg["temporal_encoder"]["d_model"]),
        nhead=int(cfg["temporal_encoder"]["nhead"]),
        num_layers=int(cfg["temporal_encoder"]["num_layers"]),
        random_state=int(cfg["project"]["seed"]),
    )
    temporal = TemporalSignalEncoder(te_cfg)
    temp_emb = temporal.fit_transform(node_signal)
    print(
        f"[stage] temporal embeddings ready: {len(temp_emb)} rows (mode={temporal.used_mode})",
        flush=True,
    )

    node_emb = graph_emb.merge(temp_emb, on=["cycle_order", "node"], how="outer")
    h_cols = [c for c in node_emb.columns if c.startswith("h_")]
    z_cols = [c for c in node_emb.columns if c.startswith("z_")]
    for c in h_cols + z_cols:
        node_emb[c] = node_emb[c].fillna(0.0)

    feat_df, censored_lb = build_feature_table(
        observations_df=obs_enriched,
        instances_df=instances,
        node_embeddings_df=node_emb,
        stats_window=int(cfg["dataset"]["rtt_window"]),
        censorship_strategy=str(cfg["dataset"]["censorship_strategy"]),
    )
    print(
        f"[stage] lifetime features ready: train={len(feat_df)} censored_lb={len(censored_lb)}",
        flush=True,
    )

    write_parquet(obs_enriched, out_dir / "observations_enriched.parquet")
    write_parquet(instances, out_dir / "route_instances.parquet")
    write_parquet(edge_df, out_dir / "topology_edges.parquet")
    write_parquet(node_feat_df, out_dir / "node_features.parquet")
    write_parquet(node_signal, out_dir / "node_signal.parquet")
    write_parquet(node_emb, out_dir / "node_embeddings.parquet")
    write_parquet(feat_df, out_dir / "lifetime_features.parquet")
    write_parquet(censored_lb, out_dir / "censored_lower_bounds.parquet")

    manifest = {
        "temporal_encoder_used_mode": temporal.used_mode,
        "num_instances": int(len(instances)),
        "num_features": int(len(feat_df)),
        "metadata": build_run_metadata(cfg, cwd="."),
    }
    write_json(out_dir / "route_instance_manifest.json", manifest)

    print("Saved route-instance and feature artifacts to data/processed")
    print(f"instances={len(instances)} features={len(feat_df)} encoder_mode={temporal.used_mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
