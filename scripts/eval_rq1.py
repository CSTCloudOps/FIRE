#!/usr/bin/env python3
"""Evaluate RQ1: lifetime prediction effectiveness."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import pandas as pd

from src.evaluation.rq1 import evaluate_rq1
from src.utils.config import load_config
from src.utils.io import ensure_dir, write_json, write_parquet
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--pred-file", default="results/predictions/lifetime_predictions.parquet")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    pred_df = pd.read_parquet(args.pred_file)
    table_df, ecdf_df = evaluate_rq1(pred_df)

    tdir = Path(cfg["paths"]["results_root"]) / "tables"
    pdir = Path(cfg["paths"]["results_root"]) / "predictions"
    ensure_dir(tdir)
    ensure_dir(pdir)

    table_df.to_csv(tdir / "rq1_main.csv", index=False)
    write_parquet(ecdf_df, pdir / "rq1_ecdf.parquet")

    summary = {
        "rq": "RQ1",
        "num_samples": int(len(pred_df)),
        "num_eval_samples": int(len(pred_df.dropna(subset=["true_R_d_seconds", "predicted_Rhat_d_seconds"]))),
        "metadata": build_run_metadata(cfg, cwd="."),
    }
    write_json(Path(cfg["paths"]["results_root"]) / "reports" / "rq1_summary.json", summary)
    print(f"RQ1 table saved: {tdir / 'rq1_main.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
