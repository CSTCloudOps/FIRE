"""Structured evidence construction for anomaly and RCA."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from src.data.path_cleaner import path_to_edges


def _first_divergence(old: list[str], new: list[str]) -> tuple[int | None, str | None]:
    n = min(len(old), len(new))
    for i in range(n):
        if old[i] != new[i]:
            boundary = old[i - 1] if i > 0 else old[i]
            return i, boundary
    if len(old) != len(new):
        idx = n
        boundary = old[n - 1] if old else None
        return idx, boundary
    return None, None


def _local_rtt_shift(prev_rtts: list[float], new_rtts: list[float], idx: int | None) -> float:
    if idx is None:
        return 0.0
    i0 = max(0, idx - 1)
    i1 = idx + 2
    a = prev_rtts[i0:i1] if prev_rtts else []
    b = new_rtts[i0:i1] if new_rtts else []
    if not a or not b:
        return 0.0
    return float(np.mean(b) - np.mean(a))


def _to_link_entity(link: tuple[str, str]) -> str:
    return f"link:{link[0]}->{link[1]}"


def _to_node_entity(node: str) -> str:
    return f"node:{node}"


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
    if isinstance(x, float) and np.isnan(x):
        return []
    try:
        return list(x)
    except TypeError:
        return [x]


def build_structured_evidence(
    scored_df: pd.DataFrame,
    observations_df: pd.DataFrame,
    theta: float,
) -> pd.DataFrame:
    """Build evidence objects for events where S_d(t) >= theta."""
    obs = observations_df.sort_values(["destination", "timestamp_utc"]).copy()
    sc = scored_df.copy()

    key_cols = ["destination", "timestamp_utc", "cycle_order"]
    merged = sc.merge(
        obs[
            [
                "destination",
                "timestamp_utc",
                "cycle_order",
                "as_path",
                "ip_path",
                "rtt_path",
                "path_signature",
            ]
        ],
        on=key_cols,
        how="left",
    )

    merged = merged.sort_values(["destination", "timestamp_utc"]).reset_index(drop=True)
    merged["is_anomaly"] = merged["S_d"] >= theta

    events: list[dict[str, Any]] = []

    for destination, grp in merged.groupby("destination", sort=False):
        grp = grp.reset_index(drop=True)
        for i in range(len(grp) - 1):
            row = grp.loc[i]
            if not bool(row["is_anomaly"]):
                continue

            prev_path = _safe_list(row["as_path"])
            next_row = grp.loc[i + 1]
            new_path = _safe_list(next_row["as_path"])
            if prev_path == new_path:
                # score suggests anomaly but no immediate path change: keep as anomaly candidate
                continue

            prev_nodes = set(prev_path)
            new_nodes = set(new_path)
            Nplus = sorted(list(new_nodes - prev_nodes))

            prev_edges = set(path_to_edges(prev_path))
            new_edges = set(path_to_edges(new_path))
            Eplus = sorted(list(new_edges - prev_edges))

            div_idx, boundary = _first_divergence(prev_path, new_path)
            B = [boundary] if boundary else []
            bypassed_nodes = sorted(list(prev_nodes - new_nodes))
            bypassed_links = sorted(list(prev_edges - new_edges))

            local_shift = _local_rtt_shift(
                _safe_list(row.get("rtt_path", [])),
                _safe_list(next_row.get("rtt_path", [])),
                div_idx,
            )

            candidate_entities = (
                [_to_node_entity(n) for n in Nplus]
                + [_to_link_entity(e) for e in Eplus]
                + [_to_node_entity(b) for b in B]
            )
            candidate_entities = list(dict.fromkeys(candidate_entities))

            events.append(
                {
                    "event_id": f"{destination}__{row['cycle_order']}",
                    "destination": destination,
                    "timestamp_utc": row["timestamp_utc"],
                    "predicted_remaining_lifetime": float(row["predicted_Rhat_d_seconds"]),
                    "observed_time_to_change": float(row["Delta_d_seconds"]),
                    "anomaly_score": float(row["S_d"]),
                    "previous_path": prev_path,
                    "new_path": new_path,
                    "new_nodes": Nplus,
                    "new_links": [list(x) for x in Eplus],
                    "divergence_boundary": B,
                    "bypassed_stable_nodes": bypassed_nodes,
                    "bypassed_stable_links": [list(x) for x in bypassed_links],
                    "local_rtt_shift": local_shift,
                    "shared_anomaly_entities": [],
                    "candidate_entities": candidate_entities,
                }
            )

    if not events:
        return pd.DataFrame()

    df = pd.DataFrame(events)

    # Shared entity stats across anomalies.
    cnt = Counter()
    for _, r in df.iterrows():
        for e in r["candidate_entities"]:
            cnt[e] += 1

    per_candidate_rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        prev_path = r["previous_path"]
        new_path = r["new_path"]
        stretch_change = len(new_path) - len(prev_path)
        div_boundary = set(r["divergence_boundary"])
        new_nodes = set(r["new_nodes"])
        new_links = {tuple(x) for x in r["new_links"]}
        bypassed_nodes = set(r["bypassed_stable_nodes"])

        cand_vec: dict[str, dict[str, float]] = {}
        shared_entities: list[str] = []

        for ent in r["candidate_entities"]:
            is_node = ent.startswith("node:")
            raw = ent.split(":", 1)[1]
            is_new_node = float(is_node and raw in new_nodes)
            is_new_link = 0.0
            if ent.startswith("link:"):
                link_raw = raw.split("->")
                link_t = (link_raw[0], link_raw[1]) if len(link_raw) == 2 else ("", "")
                is_new_link = float(link_t in new_links)

            is_boundary = float(is_node and raw in div_boundary)
            bypasses_stable = float((is_node and raw in div_boundary and len(bypassed_nodes) > 0) or (is_node and raw in bypassed_nodes))
            shared = float(cnt[ent] > 1)
            if shared > 0:
                shared_entities.append(ent)

            local_perturb = float(abs(r["local_rtt_shift"]) > 20.0)
            stretch = float(stretch_change)
            reuse_drop = float(len(bypassed_nodes) / max(1, len(set(prev_path))))

            cand_vec[ent] = {
                "is_new_node": is_new_node,
                "is_new_link": is_new_link,
                "is_first_divergence_boundary": is_boundary,
                "bypasses_historically_stable_segment": bypasses_stable,
                "shared_across_multiple_anomalies": shared,
                "local_temporal_perturbation": local_perturb,
                "path_stretch_change": stretch,
                "reuse_frequency_drop": reuse_drop,
            }

        row = r.to_dict()
        row["shared_anomaly_entities"] = sorted(list(set(shared_entities)))
        row["per_candidate_feature_vector"] = cand_vec
        per_candidate_rows.append(row)

    return pd.DataFrame(per_candidate_rows)
