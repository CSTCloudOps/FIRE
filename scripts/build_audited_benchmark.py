#!/usr/bin/env python3
"""Create audited template and proxy benchmark (explicitly separated)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import pandas as pd

from src.data.benchmark import build_audited_template, build_proxy_benchmark, write_benchmark_manifest
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--anomaly-file", default="results/predictions/anomaly_events.parquet")
    p.add_argument("--rca-file", default="results/predictions/rca_results.parquet")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    bdir = Path(cfg["paths"]["benchmark_dir"])
    audited_path = bdir / "audited" / "manual_template.jsonl"
    proxy_path = bdir / "proxy" / "proxy_benchmark.jsonl"

    anomaly_df = pd.read_parquet(args.anomaly_file) if Path(args.anomaly_file).exists() else pd.DataFrame()
    rca_df = pd.read_parquet(args.rca_file) if Path(args.rca_file).exists() else pd.DataFrame()

    if not anomaly_df.empty:
        build_audited_template(anomaly_df, audited_path, sample_size=200)
    else:
        audited_path.parent.mkdir(parents=True, exist_ok=True)
        audited_path.write_text("", encoding="utf-8")

    if not anomaly_df.empty and not rca_df.empty:
        build_proxy_benchmark(anomaly_df, rca_df, proxy_path)
    else:
        proxy_path.parent.mkdir(parents=True, exist_ok=True)
        proxy_path.write_text("", encoding="utf-8")

    write_benchmark_manifest(bdir, audited_path, proxy_path)
    print(f"audited template: {audited_path}")
    print(f"proxy benchmark: {proxy_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
