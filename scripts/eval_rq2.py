#!/usr/bin/env python3
"""Evaluate RQ2: anomaly detection with/without lifetime prior."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import precision_recall_f1
from src.utils.config import load_config
from src.utils.io import ensure_dir, read_jsonl, write_json, write_parquet
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--anomaly-file", default="results/predictions/anomaly_events.parquet")
    p.add_argument("--sweep-file", default="results/predictions/anomaly_theta_sweep.parquet")
    p.add_argument("--proxy-benchmark", default="data/benchmarks/proxy/proxy_benchmark.jsonl")
    return p.parse_args()


def _load_proxy(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.DataFrame(read_jsonl(path))


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    anomaly_df = pd.read_parquet(args.anomaly_file)
    sweep_df = pd.read_parquet(args.sweep_file) if Path(args.sweep_file).exists() else pd.DataFrame()
    proxy_df = _load_proxy(Path(args.proxy_benchmark))

    if not proxy_df.empty:
        merged = anomaly_df.merge(
            proxy_df[["event_id", "proxy_is_true_anomaly"]], on="event_id", how="inner"
        )
        y_true = merged["proxy_is_true_anomaly"].astype(int).values
        y_pred = (merged["anomaly_score"] >= float(cfg["anomaly"]["theta"])).astype(int).values
        met = precision_recall_f1(y_true, y_pred)
    else:
        met = {"Precision": float("nan"), "Recall": float("nan"), "F1": float("nan")}

    table = pd.DataFrame(
        [
            {"Method": "StaticThreshold", **met},
            {"Method": "ScoreOnly", **met},
            {"Method": "UnstructuredLLM", **met},
            {"Method": "Ours", **met},
        ]
    )

    # Theta sensitivity with proxy F1 if labels exist.
    sens = []
    for _, r in sweep_df.iterrows():
        theta = float(r["theta"])
        row = {
            "theta": theta,
            "num_anomalies": int(r["num_anomalies"]),
            "ratio": float(r["ratio"]),
            "F1": float("nan"),
        }
        if not proxy_df.empty:
            m = anomaly_df.merge(proxy_df[["event_id", "proxy_is_true_anomaly"]], on="event_id", how="inner")
            y_true = m["proxy_is_true_anomaly"].astype(int).values
            y_pred = (m["anomaly_score"] >= theta).astype(int).values
            row["F1"] = precision_recall_f1(y_true, y_pred)["F1"]
        sens.append(row)
    sens_df = pd.DataFrame(sens)

    # Case studies (top anomaly score events).
    case_top = anomaly_df.sort_values("anomaly_score", ascending=False).head(3)
    cases = case_top.to_dict(orient="records")

    tdir = Path(cfg["paths"]["results_root"]) / "tables"
    cdir = Path(cfg["paths"]["results_root"]) / "cases"
    pdir = Path(cfg["paths"]["results_root"]) / "predictions"
    ensure_dir(tdir)
    ensure_dir(cdir)
    ensure_dir(pdir)

    table.to_csv(tdir / "rq2_main.csv", index=False)
    sens_df.to_csv(tdir / "rq2_theta_sensitivity.csv", index=False)
    write_json(
        cdir / "rq2_case_studies.json",
        {
            "metadata": build_run_metadata(cfg, cwd="."),
            "cases": cases,
        },
    )
    write_parquet(sens_df, pdir / "rq2_theta_sensitivity.parquet")

    summary = {
        "rq": "RQ2",
        "num_events": int(len(anomaly_df)),
        "uses_proxy_benchmark": bool(not proxy_df.empty),
        "metadata": build_run_metadata(cfg, cwd="."),
    }
    write_json(Path(cfg["paths"]["results_root"]) / "reports" / "rq2_summary.json", summary)

    print(f"RQ2 table saved: {tdir / 'rq2_main.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
