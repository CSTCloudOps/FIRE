#!/usr/bin/env python3
"""Evaluate RQ3: coarse-grained root cause localization."""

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

from src.evaluation.metrics import hit_at_k, mrr
from src.utils.config import load_config
from src.utils.io import ensure_dir, read_jsonl, write_json
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--proxy-benchmark", default="data/benchmarks/proxy/proxy_benchmark.jsonl")
    return p.parse_args()


def _load(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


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


def _eval_method(pred_df: pd.DataFrame, gold_df: pd.DataFrame, name: str) -> dict:
    if pred_df.empty or gold_df.empty:
        return {"Method": name, "Hit@1": float("nan"), "Hit@3": float("nan"), "MRR": float("nan")}

    m = pred_df.merge(gold_df[["event_id", "proxy_root_cause_entity"]], on="event_id", how="inner")
    m = m.dropna(subset=["proxy_root_cause_entity"])
    if m.empty:
        return {"Method": name, "Hit@1": float("nan"), "Hit@3": float("nan"), "MRR": float("nan")}

    rank_lists = [_safe_list(x) for x in m["ranked_entities"].tolist()]
    gold = m["proxy_root_cause_entity"].tolist()
    return {
        "Method": name,
        "Hit@1": hit_at_k(rank_lists, gold, 1),
        "Hit@3": hit_at_k(rank_lists, gold, 3),
        "MRR": mrr(rank_lists, gold),
    }


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    pred_dir = Path(cfg["paths"]["results_root"]) / "predictions"
    ours = _load(pred_dir / "rca_results.parquet")
    n1 = _load(pred_dir / "rca_NovelNodeFirst.parquet")
    d1 = _load(pred_dir / "rca_DivergenceHeuristic.parquet")
    s1 = _load(pred_dir / "rca_ScoreOnly.parquet")

    proxy_df = pd.DataFrame(read_jsonl(args.proxy_benchmark)) if Path(args.proxy_benchmark).exists() else pd.DataFrame()

    table = pd.DataFrame(
        [
            _eval_method(n1, proxy_df, "NovelNodeFirst"),
            _eval_method(d1, proxy_df, "DivergenceHeuristic"),
            _eval_method(s1, proxy_df, "UnstructuredLLM"),
            _eval_method(ours, proxy_df, "Ours"),
        ]
    )

    # Grouped results by anomaly type using evidence-derived heuristics.
    evidence_path = pred_dir / "anomaly_events.parquet"
    grouped = pd.DataFrame()
    if evidence_path.exists() and not ours.empty:
        ev = pd.read_parquet(evidence_path)
        ev["anomaly_type"] = ev.apply(
            lambda r: "new_node" if len(r.get("new_nodes", [])) > 0 else ("new_link" if len(r.get("new_links", [])) > 0 else "oscillation"),
            axis=1,
        )
        g = ours.merge(ev[["event_id", "anomaly_type"]], on="event_id", how="left")
        grouped = g.groupby("anomaly_type", as_index=False).size().rename(columns={"size": "num_events"})

    # Error analysis: top misses for Ours.
    errors = []
    if not ours.empty and not proxy_df.empty:
        m = ours.merge(proxy_df[["event_id", "proxy_root_cause_entity"]], on="event_id", how="inner")
        for _, r in m.iterrows():
            ranked = r.get("ranked_entities", [])
            gold = r.get("proxy_root_cause_entity")
            if gold not in ranked[:3]:
                errors.append(
                    {
                        "event_id": r["event_id"],
                        "gold": gold,
                        "pred_top3": ranked[:3],
                    }
                )

    tdir = Path(cfg["paths"]["results_root"]) / "tables"
    rdir = Path(cfg["paths"]["results_root"]) / "reports"
    ensure_dir(tdir)
    ensure_dir(rdir)

    table.to_csv(tdir / "rq3_main.csv", index=False)
    grouped.to_csv(tdir / "rq3_grouped.csv", index=False)
    write_json(rdir / "rq3_error_analysis.json", {"errors": errors[:50]})
    write_json(rdir / "rq3_summary.json", {"metadata": build_run_metadata(cfg, cwd="."), "num_errors": len(errors)})

    print(f"RQ3 table saved: {tdir / 'rq3_main.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
