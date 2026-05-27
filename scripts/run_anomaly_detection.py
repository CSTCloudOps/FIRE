#!/usr/bin/env python3
"""Run anomaly scoring and build structured evidence."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import pandas as pd

from src.anomaly.evidence import build_structured_evidence
from src.anomaly.scoring import compute_anomaly_scores, threshold_sweep
from src.utils.config import load_config
from src.utils.io import ensure_dir, write_json, write_parquet
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--pred-file", default="results/predictions/lifetime_predictions.parquet")
    p.add_argument("--theta", type=float, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    theta = float(args.theta) if args.theta is not None else float(cfg["anomaly"]["theta"])

    pred_df = pd.read_parquet(args.pred_file)
    obs_df = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "observations_enriched.parquet")

    scored = compute_anomaly_scores(pred_df, epsilon=float(cfg["anomaly"]["epsilon"]), theta=theta)
    evidence = build_structured_evidence(scored, obs_df, theta=theta)

    out = Path(cfg["paths"]["results_root"]) / "predictions"
    ensure_dir(out)
    write_parquet(scored, out / "anomaly_scores.parquet")
    write_parquet(evidence, out / "anomaly_events.parquet")

    sweep = threshold_sweep(scored, theta_values=[float(x) for x in cfg["anomaly"]["theta_grid"]])
    write_parquet(sweep, out / "anomaly_theta_sweep.parquet")

    summary = {
        "theta": theta,
        "num_scored": int(len(scored)),
        "num_events": int(len(evidence)),
        "metadata": build_run_metadata(cfg, cwd="."),
    }
    write_json(out / "anomaly_summary.json", summary)

    print(f"anomaly_scored={len(scored)} events={len(evidence)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
