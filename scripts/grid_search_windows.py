#!/usr/bin/env python3
"""Grid search for topology/temporal window sensitivity (RQ1)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from src.data.topology import build_topology_snapshots
from src.graph.graphsage import GraphSAGEConfig, GraphSAGEStyleEncoder
from src.lifetime.features import build_feature_table
from src.lifetime.model import RFTrainConfig, predict_remaining_lifetime, time_split, train_rf_model
from src.temporal.encoder import TemporalEncoderConfig, TemporalSignalEncoder
from src.evaluation.metrics import rq1_metrics
from src.utils.config import load_config
from src.utils.io import ensure_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--grid-config", default="configs/windows_grid.yaml")
    p.add_argument("--max-combos", type=int, default=12)
    p.add_argument("--max-observations", type=int, default=30000)
    return p.parse_args()


def _build_node_signal(observations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in observations.iterrows():
        for x in r.get("asn_rtt_pairs", []):
            if x.get("asn") is not None and x.get("rtt_ms") is not None:
                rows.append({"cycle_order": int(r["cycle_order"]), "node": x["asn"], "rtt_ms": float(x["rtt_ms"])})
    if not rows:
        return pd.DataFrame(columns=["cycle_order", "node", "rtt_ms"])
    return pd.DataFrame(rows).groupby(["cycle_order", "node"], as_index=False)["rtt_ms"].mean()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    grid = load_config(args.grid_config)

    proc = Path(cfg["paths"]["processed_dir"])
    obs = pd.read_parquet(proc / "observations_enriched.parquet")
    instances = pd.read_parquet(proc / "route_instances.parquet")
    if args.max_observations > 0 and len(obs) > args.max_observations:
        obs = obs.sort_values("timestamp_utc").tail(args.max_observations).reset_index(drop=True)
    print(f"[stage] grid-search observations used: {len(obs)}", flush=True)
    node_signal = _build_node_signal(obs)

    combos = list(product(grid["windows"]["graph_window_cycles"], grid["windows"]["rtt_window"]))
    combos = combos[: args.max_combos]

    rows = []
    for idx, (gw, rw) in enumerate(combos, start=1):
        print(f"[stage] combo {idx}/{len(combos)}: graph_window={gw}, rtt_window={rw}", flush=True)
        edge_df, node_feat_df = build_topology_snapshots(obs, graph_window_cycles=int(gw))
        if node_feat_df.empty:
            continue

        gs = GraphSAGEStyleEncoder(
            GraphSAGEConfig(
                num_layers=int(cfg["graphsage"]["num_layers"]),
                embedding_dim=int(cfg["graphsage"]["embedding_dim"]),
                epochs=max(20, int(cfg["graphsage"]["epochs"]) // 2),
                random_state=int(cfg["project"]["seed"]),
            )
        )
        gemb = gs.fit_transform(node_feat_df, edge_df)

        te = TemporalSignalEncoder(
            TemporalEncoderConfig(
                mode=str(cfg["temporal_encoder"]["fallback_mode"]),
                fallback_mode=str(cfg["temporal_encoder"]["fallback_mode"]),
                history_len=int(cfg["temporal_encoder"]["history_len"]),
                d_model=int(cfg["temporal_encoder"]["d_model"]),
                nhead=int(cfg["temporal_encoder"]["nhead"]),
                num_layers=int(cfg["temporal_encoder"]["num_layers"]),
                random_state=int(cfg["project"]["seed"]),
            )
        )
        temb = te.fit_transform(node_signal)
        nemb = gemb.merge(temb, on=["cycle_order", "node"], how="outer").fillna(0.0)

        feat_df, _ = build_feature_table(
            observations_df=obs,
            instances_df=instances,
            node_embeddings_df=nemb,
            stats_window=int(rw),
            censorship_strategy="filter",
        )
        if feat_df.empty:
            continue

        train_df, val_df, test_df = time_split(
            feat_df,
            train_ratio=float(cfg["dataset"]["train_split_ratio"]),
            val_ratio=float(cfg["dataset"]["val_split_ratio"]),
        )
        if train_df.empty or test_df.empty:
            continue

        model, feat_cols, train_summary = train_rf_model(
            train_df,
            RFTrainConfig(
                random_state=int(cfg["lifetime_model"]["random_state"]),
                cv=2,
                n_jobs=int(cfg["lifetime_model"]["n_jobs"]),
                grid={"n_estimators": [100], "max_depth": [8], "min_samples_split": [2], "min_samples_leaf": [1]},
                use_log_target=bool(cfg["lifetime_model"].get("use_log_target", True)),
                use_sample_weight=bool(cfg["lifetime_model"].get("use_sample_weight", True)),
                sample_weight_alpha=float(cfg["lifetime_model"].get("sample_weight_alpha", 0.5)),
                tune_blend_on_val=bool(cfg["lifetime_model"].get("tune_blend_on_val", True)),
            ),
            val_df=val_df,
        )
        pred = predict_remaining_lifetime(
            model,
            test_df,
            feat_cols,
            aux=train_summary.get("aux", {}),
        )
        met = rq1_metrics(pred["true_R_d_seconds"].values, pred["predicted_Rhat_d_seconds"].values)

        rows.append({"graph_window_cycles": gw, "rtt_window": rw, **met})

    out = pd.DataFrame(rows)
    tdir = Path(cfg["paths"]["results_root"]) / "tables"
    ensure_dir(tdir)
    out.to_csv(tdir / "rq1_window_sensitivity.csv", index=False)
    print(f"Window grid results: {len(out)} rows -> {tdir / 'rq1_window_sensitivity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
