#!/usr/bin/env python3
"""Plot sensitivity analyses for RQ1/RQ2."""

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
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    md = build_run_metadata(cfg, cwd=".")

    tdir = Path(cfg["paths"]["results_root"]) / "tables"
    fig_dir = Path(cfg["paths"]["results_root"]) / "figures"
    ensure_dir(fig_dir)

    rq2_path = tdir / "rq2_theta_sensitivity.csv"
    if rq2_path.exists():
        rq2 = pd.read_csv(rq2_path)
        plt.figure(figsize=(7, 5), dpi=180)
        plt.plot(rq2["theta"], rq2["ratio"], marker="o", lw=2, label="Anomaly Ratio")
        if "F1" in rq2.columns and rq2["F1"].notna().any():
            plt.plot(rq2["theta"], rq2["F1"], marker="s", lw=2, label="F1")
        plt.xlabel("Threshold theta")
        plt.ylabel("Value")
        plt.title("RQ2: Sensitivity to Anomaly Threshold")
        plt.grid(alpha=0.3)
        plt.legend()
        meta = (
            f"time={md['generated_at_utc']} | data={md['data_version']} | "
            f"cfg={md['config_version']} | git={md['git_commit_hash']}"
        )
        plt.figtext(0.01, 0.01, meta, fontsize=7, ha="left")
        plt.tight_layout()
        plt.savefig(fig_dir / "rq2_sensitivity.png", dpi=300)
        plt.savefig(fig_dir / "rq2_sensitivity.pdf")

    rq1_win_path = tdir / "rq1_window_sensitivity.csv"
    if rq1_win_path.exists():
        rq1 = pd.read_csv(rq1_win_path)
        if not rq1.empty:
            plt.figure(figsize=(7, 5), dpi=180)
            for gw, grp in rq1.groupby("graph_window_cycles"):
                plt.plot(grp["rtt_window"], grp["Avg.RE"], marker="o", lw=2, label=f"Wg={gw}")
            plt.xlabel("RTT Window")
            plt.ylabel("Avg.RE")
            plt.title("RQ1: Window Sensitivity")
            plt.grid(alpha=0.3)
            plt.legend()
            meta = (
                f"time={md['generated_at_utc']} | data={md['data_version']} | "
                f"cfg={md['config_version']} | git={md['git_commit_hash']}"
            )
            plt.figtext(0.01, 0.01, meta, fontsize=7, ha="left")
            plt.tight_layout()
            plt.savefig(fig_dir / "rq1_window_sensitivity.png", dpi=300)
            plt.savefig(fig_dir / "rq1_window_sensitivity.pdf")

    print(f"Sensitivity figures saved in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
