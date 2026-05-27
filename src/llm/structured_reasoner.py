"""Structured LLM-guided anomaly decision and RCA ranking."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.llm.client import MockLLMClient, OpenAIClient
from src.rca.rules import rank_candidates_with_rules


def run_structured_reasoning(
    evidence_df: pd.DataFrame,
    llm_mode: str = "mock",
    llm_model: str = "gpt-4.1-mini",
    llm_base_url: str | None = None,
    top_k: int = 5,
) -> pd.DataFrame:
    if evidence_df.empty:
        return pd.DataFrame()

    if llm_mode == "openai":
        client = OpenAIClient(model=llm_model, base_url=llm_base_url)
    else:
        client = MockLLMClient()

    rows: list[dict[str, Any]] = []
    for _, r in evidence_df.iterrows():
        ev = r.to_dict()
        pre_rank = rank_candidates_with_rules(ev, top_k=top_k)
        llm_out = client.reason(ev, pre_rank).to_dict()

        ranked_entities = pre_rank.get("ranked_entities", [])
        rows.append(
            {
                "event_id": ev.get("event_id"),
                "destination": ev.get("destination"),
                "timestamp_utc": ev.get("timestamp_utc"),
                "anomaly_decision": llm_out["anomaly_decision"],
                "anomaly_severity": llm_out["anomaly_severity"],
                "suspicious_nodes": llm_out["suspicious_nodes"],
                "suspicious_links": llm_out["suspicious_links"],
                "ranked_entities": ranked_entities,
                "top1_entity": ranked_entities[0] if ranked_entities else None,
                "concise_rationale": llm_out["concise_rationale"],
                "confidence": llm_out["confidence"],
                "entity_scores": pre_rank.get("entity_scores", {}),
                "entity_reasons": pre_rank.get("entity_reasons", {}),
                "llm_mode": llm_mode,
            }
        )

    return pd.DataFrame(rows)
