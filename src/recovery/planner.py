"""Risk-aware recovery planner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.path_cleaner import path_to_edges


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


def _entity_sets_from_rca(rca_row: dict[str, Any], avoid_top_n: int) -> tuple[set[str], set[str]]:
    nodes = set(_safe_list(rca_row.get("suspicious_nodes", []))[:avoid_top_n])
    links = set(_safe_list(rca_row.get("suspicious_links", []))[:avoid_top_n])
    return nodes, links


def _risk_node(path: list[str], suspicious_nodes: set[str]) -> float:
    path = _safe_list(path)
    if not path:
        return 1.0
    entities = {f"node:{x}" for x in path}
    return len(entities & suspicious_nodes) / max(1, len(entities))


def _risk_link(path: list[str], suspicious_links: set[str]) -> float:
    path = _safe_list(path)
    links = {f"link:{u}->{v}" for u, v in path_to_edges(path)}
    if not links:
        return 0.0
    return len(links & suspicious_links) / max(1, len(links))


def _novelty(path_signature: str, cands_df: pd.DataFrame) -> float:
    # Lower novelty for known frequent paths.
    row = cands_df[cands_df["path_signature"] == path_signature]
    if row.empty:
        return 1.0
    freq = float(row.iloc[0]["frequency"])
    fmax = float(cands_df["frequency"].max()) if len(cands_df) else 1.0
    return 1.0 - (freq / max(1.0, fmax))


def _reliability(path_signature: str, cands_df: pd.DataFrame) -> float:
    row = cands_df[cands_df["path_signature"] == path_signature]
    if row.empty:
        return 0.0
    return float(row.iloc[0]["reliability"])


def rank_recovery_candidates(
    destination: str,
    current_path: list[str],
    cands_df: pd.DataFrame,
    rca_row: dict[str, Any],
    mode: str,
    top_k: int,
    avoid_top_n: int,
    lambda1: float,
    lambda2: float,
    lambda3: float,
    lambda4: float,
) -> list[dict[str, Any]]:
    suspicious_nodes, suspicious_links = _entity_sets_from_rca(rca_row, avoid_top_n=avoid_top_n)

    rows = []
    for _, r in cands_df.iterrows():
        path = _safe_list(r["path_example"])
        sig = r["path_signature"]

        rn = _risk_node(path, suspicious_nodes)
        rl = _risk_link(path, suspicious_links)

        if mode == "hard" and (rn > 0 or rl > 0):
            continue

        nov = _novelty(sig, cands_df)
        rel = _reliability(sig, cands_df)

        J = lambda1 * rn + lambda2 * rl + lambda3 * nov - lambda4 * rel

        reused_seg = _shared_segments(_safe_list(current_path), path)
        avoided = sorted(list((set([f"node:{x}" for x in path]) & suspicious_nodes)))

        rows.append(
            {
                "destination": destination,
                "candidate_path_signature": sig,
                "candidate_path": path,
                "RiskNode": rn,
                "RiskLink": rl,
                "Novelty": nov,
                "Reliability": rel,
                "J_d": J,
                "avoided_suspicious_entities": avoided,
                "reused_reliable_segments": reused_seg,
                "explanation": (
                    f"mode={mode}; avoid_top_n={avoid_top_n}; "
                    f"RiskNode={rn:.3f}, RiskLink={rl:.3f}, Novelty={nov:.3f}, Reliability={rel:.3f}"
                ),
            }
        )

    rows = sorted(rows, key=lambda x: x["J_d"])
    return rows[:top_k]


def _shared_segments(a: list[str], b: list[str]) -> list[str]:
    shared = []
    for i in range(min(len(a), len(b)) - 1):
        if a[i] == b[i] and a[i + 1] == b[i + 1]:
            shared.append(f"{a[i]}->{a[i + 1]}")
    return shared
