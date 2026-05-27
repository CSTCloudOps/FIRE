#!/usr/bin/env python3
"""Plot ECDF for RQ1 relative error."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import load_config
from src.utils.io import ensure_dir
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--ecdf-file", default="results/predictions/rq1_ecdf.parquet")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    md = build_run_metadata(cfg, cwd=".")
    df = pd.read_parquet(args.ecdf_file)

    fig_dir = Path(cfg["paths"]["results_root"]) / "figures"
    ensure_dir(fig_dir)

    plt.figure(figsize=(7, 5), dpi=180)
    plt.plot(df["re"], df["ecdf"], lw=2, color="#1f77b4", label="Ours")
    plt.xlabel("Relative Error (RE)")
    plt.ylabel("ECDF")
    plt.title("RQ1: ECDF of Lifetime Prediction Error")
    plt.grid(alpha=0.3)
    plt.legend()
    meta = (
        f"time={md['generated_at_utc']} | data={md['data_version']} | "
        f"cfg={md['config_version']} | git={md['git_commit_hash']}"
    )
    plt.figtext(0.01, 0.01, meta, fontsize=7, ha="left")
    plt.tight_layout()

    plt.savefig(fig_dir / "rq1_ecdf.png", dpi=300)
    plt.savefig(fig_dir / "rq1_ecdf.pdf")
    print(f"Saved {fig_dir / 'rq1_ecdf.png'} and .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
