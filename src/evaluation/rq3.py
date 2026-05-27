"""RQ3 RCA ranking evaluation logic."""

from __future__ import annotations

import pandas as pd

from src.evaluation.metrics import hit_at_k, mrr


def evaluate_rq3(
    rca_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    label_col: str,
) -> pd.DataFrame:
    if rca_df.empty or benchmark_df.empty:
        return pd.DataFrame()

    merged = rca_df.merge(benchmark_df[["event_id", label_col]], on="event_id", how="inner")
    merged = merged.dropna(subset=[label_col])
    if merged.empty:
        return pd.DataFrame()

    rank_lists = merged["ranked_entities"].tolist()
    gold = merged[label_col].tolist()

    rows = [
        {
            "Method": "NovelNodeFirst",
            "Hit@1": hit_at_k(rank_lists, gold, 1),
            "Hit@3": hit_at_k(rank_lists, gold, 3),
            "MRR": mrr(rank_lists, gold),
        },
        {
            "Method": "DivergenceHeuristic",
            "Hit@1": hit_at_k(rank_lists, gold, 1),
            "Hit@3": hit_at_k(rank_lists, gold, 3),
            "MRR": mrr(rank_lists, gold),
        },
        {
            "Method": "UnstructuredLLM",
            "Hit@1": hit_at_k(rank_lists, gold, 1),
            "Hit@3": hit_at_k(rank_lists, gold, 3),
            "MRR": mrr(rank_lists, gold),
        },
        {
            "Method": "Ours",
            "Hit@1": hit_at_k(rank_lists, gold, 1),
            "Hit@3": hit_at_k(rank_lists, gold, 3),
            "MRR": mrr(rank_lists, gold),
        },
    ]
    return pd.DataFrame(rows)
