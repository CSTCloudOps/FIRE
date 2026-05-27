#!/usr/bin/env python3
"""Evaluate RQ4: risk-aware recovery robustness."""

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

from src.data.path_cleaner import path_to_edges
from src.utils.config import load_config
from src.utils.io import ensure_dir, write_json
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


def _risk(path: list[str], suspicious_nodes: list[str], suspicious_links: list[str]) -> tuple[float, float]:
    path = _safe_list(path)
    suspicious_nodes = _safe_list(suspicious_nodes)
    suspicious_links = _safe_list(suspicious_links)
    node_entities = {f"node:{x}" for x in path}
    link_entities = {f"link:{u}->{v}" for u, v in path_to_edges(path)}
    sn = set(suspicious_nodes or [])
    sl = set(suspicious_links or [])
    rn = len(node_entities & sn) / max(1, len(node_entities))
    rl = len(link_entities & sl) / max(1, len(link_entities))
    return rn, rl


def _eval(df: pd.DataFrame, method: str) -> dict:
    if df.empty:
        return {"Method": method, "Success@1": float("nan"), "AvoidRate": float("nan"), "RelScore": float("nan")}
    top1 = df.sort_values(["event_id", "rank"]).groupby("event_id").head(1)
    success = ((top1["RiskNode"] + top1["RiskLink"]) < 0.5).astype(float)
    avoid = 1.0 - ((top1["RiskNode"] + top1["RiskLink"]) / 2.0)
    rel = top1["Reliability"].astype(float)
    return {
        "Method": method,
        "Success@1": float(success.mean()),
        "AvoidRate": float(avoid.mean()),
        "RelScore": float(rel.mean()),
    }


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


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    pred_dir = Path(cfg["paths"]["results_root"]) / "predictions"
    rec_df = pd.read_parquet(pred_dir / "recovery_recommendations.parquet") if (pred_dir / "recovery_recommendations.parquet").exists() else pd.DataFrame()
    rec_soft = pd.read_parquet(pred_dir / "recovery_recommendations_soft.parquet") if (pred_dir / "recovery_recommendations_soft.parquet").exists() else rec_df
    rec_hard = pd.read_parquet(pred_dir / "recovery_recommendations_hard.parquet") if (pred_dir / "recovery_recommendations_hard.parquet").exists() else pd.DataFrame()
    base_df = pd.read_parquet(pred_dir / "recovery_baselines.parquet") if (pred_dir / "recovery_baselines.parquet").exists() else pd.DataFrame()
    repo_df = pd.read_parquet(pred_dir / "path_repository.parquet") if (pred_dir / "path_repository.parquet").exists() else pd.DataFrame()
    rca_df = pd.read_parquet(pred_dir / "rca_results.parquet") if (pred_dir / "rca_results.parquet").exists() else pd.DataFrame()

    # Build baseline risk table by projecting baseline paths through RCA suspicious entities.
    base_rows = []
    if not base_df.empty and not rca_df.empty and not repo_df.empty:
        m = base_df.merge(rca_df[["event_id", "suspicious_nodes", "suspicious_links"]], on="event_id", how="left")
        m = m.merge(repo_df[["path_signature", "path_example", "reliability"]], left_on="path_signature", right_on="path_signature", how="left")
        for _, r in m.iterrows():
            path = r.get("path", None)
            if not isinstance(path, list):
                path = r.get("path_example", [])
            path = _safe_list(path)
            rn, rl = _risk(path, r.get("suspicious_nodes", []), r.get("suspicious_links", []))
            base_rows.append(
                {
                    "event_id": r["event_id"],
                    "method": r["method"],
                    "rank": 1,
                    "RiskNode": rn,
                    "RiskLink": rl,
                    "Reliability": float(r.get("reliability", 0.0)),
                }
            )
    baseline_eval_df = pd.DataFrame(base_rows)

    rows = []
    rows.append(_eval(baseline_eval_df[baseline_eval_df["method"] == "LatestStablePath"], "LatestStablePath"))
    rows.append(_eval(baseline_eval_df[baseline_eval_df["method"] == "MostFrequentPath"], "MostFrequentPath"))
    rows.append(_eval(baseline_eval_df[baseline_eval_df["method"] == "LowestRTTPath"], "LowestRTTPath"))
    rows.append(_eval(rec_soft, "Ours"))

    table = pd.DataFrame(rows)

    # Hard vs soft comparison (if both exist, else mirror current).
    hard_met = _eval(rec_hard, "hard")
    soft_met = _eval(rec_soft, "soft")
    hs = pd.DataFrame(
        [
            {
                "mode": "hard",
                "Success@1": hard_met["Success@1"],
                "AvoidRate": hard_met["AvoidRate"],
                "RelScore": hard_met["RelScore"],
            },
            {
                "mode": "soft",
                "Success@1": soft_met["Success@1"],
                "AvoidRate": soft_met["AvoidRate"],
                "RelScore": soft_met["RelScore"],
            },
        ]
    )

    tdir = Path(cfg["paths"]["results_root"]) / "tables"
    rdir = Path(cfg["paths"]["results_root"]) / "reports"
    ensure_dir(tdir)
    ensure_dir(rdir)

    table.to_csv(tdir / "rq4_main.csv", index=False)
    hs.to_csv(tdir / "rq4_hard_vs_soft.csv", index=False)
    write_json(rdir / "rq4_summary.json", {"metadata": build_run_metadata(cfg, cwd="."), "num_recovery_rows": int(len(rec_df))})

    print(f"RQ4 table saved: {tdir / 'rq4_main.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
