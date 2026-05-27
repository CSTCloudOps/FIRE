#!/usr/bin/env python3
"""Run RCA baselines and structured LLM-guided reasoning."""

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

from src.llm.structured_reasoner import run_structured_reasoning
from src.rca.baselines import BASELINE_REGISTRY, run_baseline
from src.rca.rules import rank_candidates_with_rules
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
    p.add_argument("--evidence-file", default="results/predictions/anomaly_events.parquet")
    p.add_argument(
        "--method",
        default="Ours",
        choices=["Ours", "NovelNodeFirst", "DivergenceHeuristic", "ScoreOnly"],
    )
    return p.parse_args()


def _run_rule_only(evidence_df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    rows = []
    for _, r in evidence_df.iterrows():
        ev = r.to_dict()
        ranked = rank_candidates_with_rules(ev, top_k=top_k)
        rows.append(
            {
                "event_id": ev["event_id"],
                "destination": ev["destination"],
                "timestamp_utc": ev["timestamp_utc"],
                "anomaly_decision": float(ev.get("anomaly_score", 0.0)) >= 1.0,
                "anomaly_severity": "high" if float(ev.get("anomaly_score", 0.0)) >= 2.0 else "medium",
                "suspicious_nodes": ranked["suspicious_nodes"],
                "suspicious_links": ranked["suspicious_links"],
                "ranked_entities": ranked["ranked_entities"],
                "top1_entity": ranked["ranked_entities"][0] if ranked["ranked_entities"] else None,
                "concise_rationale": "Deterministic structured RCA rules.",
                "confidence": 0.7,
                "entity_scores": ranked["entity_scores"],
                "entity_reasons": ranked["entity_reasons"],
                "llm_mode": "rules-only",
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    evidence_df = pd.read_parquet(args.evidence_file)
    out_dir = Path(cfg["paths"]["results_root"]) / "predictions"
    ensure_dir(out_dir)

    top_k = int(cfg["rca"]["top_k"])
    if args.method == "Ours":
        rca_df = run_structured_reasoning(
            evidence_df,
            llm_mode=str(cfg["rca"]["llm_mode"]),
            llm_model=str(cfg["rca"]["llm_model"]),
            llm_base_url=cfg["rca"].get("llm_base_url"),
            top_k=top_k,
        )
    elif args.method in BASELINE_REGISTRY:
        rows = []
        for _, r in evidence_df.iterrows():
            ev = r.to_dict()
            out = run_baseline(args.method, ev, top_k=top_k)
            ranked_entities = _safe_list(out.get("ranked_entities", []))
            rows.append(
                {
                    "event_id": ev["event_id"],
                    "destination": ev["destination"],
                    "timestamp_utc": ev["timestamp_utc"],
                    "anomaly_decision": float(ev.get("anomaly_score", 0.0)) >= 1.0,
                    "anomaly_severity": "medium",
                    "suspicious_nodes": _safe_list(out.get("suspicious_nodes", [])),
                    "suspicious_links": _safe_list(out.get("suspicious_links", [])),
                    "ranked_entities": ranked_entities,
                    "top1_entity": ranked_entities[0] if len(ranked_entities) > 0 else None,
                    "concise_rationale": out["concise_rationale"],
                    "confidence": out["confidence"],
                    "llm_mode": args.method,
                }
            )
        rca_df = pd.DataFrame(rows)
    else:
        rca_df = _run_rule_only(evidence_df, top_k=top_k)

    write_parquet(rca_df, out_dir / "rca_results.parquet")

    # Also export all deterministic baselines for direct comparison.
    for baseline in ["NovelNodeFirst", "DivergenceHeuristic", "ScoreOnly"]:
        rows = []
        for _, r in evidence_df.iterrows():
            ev = r.to_dict()
            out = run_baseline(baseline, ev, top_k=top_k)
            ranks = _safe_list(out.get("ranked_entities", []))
            rows.append(
                {
                    "event_id": ev["event_id"],
                    "destination": ev["destination"],
                    "timestamp_utc": ev["timestamp_utc"],
                    "ranked_entities": ranks,
                    "top1_entity": ranks[0] if len(ranks) > 0 else None,
                }
            )
        write_parquet(pd.DataFrame(rows), out_dir / f"rca_{baseline}.parquet")

    print(f"RCA done: method={args.method} events={len(rca_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
