#!/usr/bin/env python3
"""Plot anomaly/recovery case studies."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import load_config
from src.utils.io import ensure_dir
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--case-json", default="results/cases/rq2_case_studies.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    md = build_run_metadata(cfg, cwd=".")

    fig_dir = Path(cfg["paths"]["results_root"]) / "figures"
    ensure_dir(fig_dir)

    case_path = Path(args.case_json)
    if case_path.exists() and case_path.stat().st_size > 0:
        data = json.loads(case_path.read_text(encoding="utf-8"))
        cases = data.get("cases", [])
    else:
        cases = []

    if cases:
        names = [f"{c.get('destination')}@{str(c.get('timestamp_utc'))[:19]}" for c in cases]
        scores = [float(c.get("anomaly_score", 0.0)) for c in cases]

        plt.figure(figsize=(9, 5), dpi=180)
        plt.bar(range(len(names)), scores, color="#2ca02c")
        plt.xticks(range(len(names)), names, rotation=25, ha="right")
        plt.ylabel("Anomaly Score")
        plt.title("RQ2 Case Studies: Top Anomaly Events")
        meta = (
            f"time={md['generated_at_utc']} | data={md['data_version']} | "
            f"cfg={md['config_version']} | git={md['git_commit_hash']}"
        )
        plt.figtext(0.01, 0.01, meta, fontsize=7, ha="left")
        plt.tight_layout()
        plt.savefig(fig_dir / "rq2_case_studies.png", dpi=300)
        plt.savefig(fig_dir / "rq2_case_studies.pdf")

    # Recovery case study from recommendations.
    rec_path = Path(cfg["paths"]["results_root"]) / "predictions" / "recovery_recommendations.parquet"
    if rec_path.exists():
        rec = pd.read_parquet(rec_path)
        if not rec.empty:
            top = rec.sort_values(["event_id", "rank"]).groupby("event_id").head(1).head(8)
            labels = top["event_id"].tolist()
            costs = top["J_d"].astype(float).tolist()
            plt.figure(figsize=(9, 5), dpi=180)
            plt.bar(range(len(labels)), costs, color="#ff7f0e")
            plt.xticks(range(len(labels)), labels, rotation=25, ha="right")
            plt.ylabel("Recovery Cost J_d")
            plt.title("RQ4 Case Studies: Top-1 Recovery Cost")
            meta = (
                f"time={md['generated_at_utc']} | data={md['data_version']} | "
                f"cfg={md['config_version']} | git={md['git_commit_hash']}"
            )
            plt.figtext(0.01, 0.01, meta, fontsize=7, ha="left")
            plt.tight_layout()
            plt.savefig(fig_dir / "rq4_case_studies.png", dpi=300)
            plt.savefig(fig_dir / "rq4_case_studies.pdf")

    print(f"Case-study figures saved in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
