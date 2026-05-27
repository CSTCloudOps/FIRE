"""Deterministic RCA baselines for comparison."""

from __future__ import annotations

from typing import Any

import numpy as np


def _safe_list(x: Any) -> list[Any]:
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


def novel_node_first(evidence: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    new_nodes = [f"node:{x}" for x in _safe_list(evidence.get("new_nodes", []))]
    new_links = [f"link:{x[0]}->{x[1]}" for x in _safe_list(evidence.get("new_links", []))]
    boundaries = [f"node:{x}" for x in _safe_list(evidence.get("divergence_boundary", []))]
    ranked = list(
        dict.fromkeys(new_nodes + new_links + boundaries + _safe_list(evidence.get("candidate_entities", [])))
    )
    return {
        "ranked_entities": ranked[:top_k],
        "suspicious_nodes": [x for x in ranked if x.startswith("node:")][:top_k],
        "suspicious_links": [x for x in ranked if x.startswith("link:")][:top_k],
        "concise_rationale": "NovelNodeFirst prioritizes unseen nodes, then links, then boundary.",
        "confidence": 0.55,
    }


def divergence_heuristic(evidence: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    boundary = [f"node:{x}" for x in _safe_list(evidence.get("divergence_boundary", []))]
    new_links = [f"link:{x[0]}->{x[1]}" for x in _safe_list(evidence.get("new_links", []))]
    ranked = list(dict.fromkeys(boundary + new_links + _safe_list(evidence.get("candidate_entities", []))))
    return {
        "ranked_entities": ranked[:top_k],
        "suspicious_nodes": [x for x in ranked if x.startswith("node:")][:top_k],
        "suspicious_links": [x for x in ranked if x.startswith("link:")][:top_k],
        "concise_rationale": "DivergenceHeuristic focuses on first divergence boundary and outgoing links.",
        "confidence": 0.52,
    }


def score_only(evidence: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    ranked = _safe_list(evidence.get("candidate_entities", []))[:top_k]
    return {
        "ranked_entities": ranked,
        "suspicious_nodes": [x for x in ranked if x.startswith("node:")][:top_k],
        "suspicious_links": [x for x in ranked if x.startswith("link:")][:top_k],
        "concise_rationale": "ScoreOnly keeps candidate order without structural RCA rules.",
        "confidence": 0.40,
    }


BASELINE_REGISTRY = {
    "NovelNodeFirst": novel_node_first,
    "DivergenceHeuristic": divergence_heuristic,
    "ScoreOnly": score_only,
}


def run_baseline(name: str, evidence: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    if name not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown RCA baseline: {name}")
    return BASELINE_REGISTRY[name](evidence, top_k=top_k)
