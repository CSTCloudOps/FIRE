#!/usr/bin/env python3
"""Run risk-aware recovery recommendation."""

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

from src.recovery.baselines import run_all_baselines
from src.recovery.planner import rank_recovery_candidates
from src.recovery.repository import build_path_repository, retrieve_candidates
from src.utils.config import load_config
from src.utils.io import ensure_dir, write_parquet


def _safe_list(x):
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--rca-file", default="results/predictions/rca_results.parquet")
    p.add_argument("--evidence-file", default="results/predictions/anomaly_events.parquet")
    p.add_argument("--mode", choices=["hard", "soft"], default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    proc = Path(cfg["paths"]["processed_dir"])
    instances = pd.read_parquet(proc / "route_instances.parquet")
    obs = pd.read_parquet(proc / "observations_enriched.parquet")
    rca_df = pd.read_parquet(args.rca_file)
    evidence_df = pd.read_parquet(args.evidence_file)

    repo = build_path_repository(instances, obs)

    default_mode = str(cfg["recovery"]["mode"])
    mode = args.mode if args.mode is not None else default_mode
    top_k = int(cfg["recovery"]["top_k"])
    avoid_top_n = int(cfg["recovery"]["avoid_top_n"])
    l1 = float(cfg["recovery"]["lambda1"])
    l2 = float(cfg["recovery"]["lambda2"])
    l3 = float(cfg["recovery"]["lambda3"])
    l4 = float(cfg["recovery"]["lambda4"])

    merged = evidence_df.merge(
        rca_df[["event_id", "suspicious_nodes", "suspicious_links", "ranked_entities"]],
        on="event_id",
        how="left",
    )
    max_events = int(cfg["recovery"].get("max_events", 0))
    if max_events > 0 and len(merged) > max_events:
        merged = merged.sort_values("anomaly_score", ascending=False).head(max_events).reset_index(drop=True)
    print(f"[stage] recovery events to process: {len(merged)}", flush=True)

    rec_rows = []
    baseline_rows = []

    for idx, ev in merged.iterrows():
        destination = ev["destination"]
        current_path = _safe_list(ev.get("new_path"))
        if len(current_path) == 0:
            current_path = _safe_list(ev.get("previous_path"))
        cands = retrieve_candidates(repo, destination=destination, current_path=current_path, top_n=30)
        if cands.empty:
            continue

        ranked = rank_recovery_candidates(
            destination=destination,
            current_path=current_path,
            cands_df=cands,
            rca_row=ev.to_dict(),
            mode=mode,
            top_k=top_k,
            avoid_top_n=avoid_top_n,
            lambda1=l1,
            lambda2=l2,
            lambda3=l3,
            lambda4=l4,
        )

        for i, row in enumerate(ranked, start=1):
            row2 = dict(row)
            row2["event_id"] = ev["event_id"]
            row2["rank"] = i
            rec_rows.append(row2)

        for b in run_all_baselines(cands):
            b2 = dict(b)
            b2["event_id"] = ev["event_id"]
            b2["destination"] = destination
            baseline_rows.append(b2)

        if (idx + 1) % 1000 == 0:
            print(f"[stage] processed {idx + 1} / {len(merged)} recovery events", flush=True)

    rec_df = pd.DataFrame(rec_rows)
    base_df = pd.DataFrame(baseline_rows)

    out = Path(cfg["paths"]["results_root"]) / "predictions"
    ensure_dir(out)
    write_parquet(rec_df, out / f"recovery_recommendations_{mode}.parquet")
    if args.mode is None or mode == default_mode:
        write_parquet(rec_df, out / "recovery_recommendations.parquet")
    write_parquet(base_df, out / "recovery_baselines.parquet")
    write_parquet(repo, out / "path_repository.parquet")

    print(f"Recovery generated: {len(rec_df)} recommendations, {len(base_df)} baseline rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
