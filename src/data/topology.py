"""Topology snapshot generation and node-level feature extraction."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any

import pandas as pd

from src.data.path_cleaner import path_to_edges


def _edges_for_cycle(paths: list[list[str]]) -> Counter:
    c = Counter()
    for p in paths:
        for e in path_to_edges(p):
            c[e] += 1
    return c


def build_topology_snapshots(
    observations: pd.DataFrame,
    graph_window_cycles: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build G(t) snapshots with weighted edges and node features.

    Uses an incremental rolling window to avoid O(num_cycles * num_observations) scans.
    """
    if observations.empty:
        return pd.DataFrame(), pd.DataFrame()

    obs = observations.sort_values("cycle_order").copy()
    cycle_to_paths: dict[int, list[list[str]]] = (
        obs.groupby("cycle_order")["as_path"].apply(list).to_dict()
    )
    cycle_orders = sorted(cycle_to_paths.keys())

    edge_rows: list[dict[str, Any]] = []
    node_rows: list[dict[str, Any]] = []

    rolling_edge_counter: Counter = Counter()
    window_counters: deque[tuple[int, Counter]] = deque()
    prev_neighbors: dict[str, set[str]] = {}

    for co in cycle_orders:
        cur_counter = _edges_for_cycle(cycle_to_paths.get(co, []))
        rolling_edge_counter.update(cur_counter)
        window_counters.append((co, cur_counter))

        min_allowed = co - graph_window_cycles + 1
        while window_counters and window_counters[0][0] < min_allowed:
            _, old_counter = window_counters.popleft()
            for e, wt in old_counter.items():
                rolling_edge_counter[e] -= wt
                if rolling_edge_counter[e] <= 0:
                    del rolling_edge_counter[e]

        neighbor_map: dict[str, set[str]] = defaultdict(set)
        node_weighted_degree: dict[str, int] = defaultdict(int)
        for (u, v), wt in rolling_edge_counter.items():
            edge_rows.append({"cycle_order": int(co), "src": u, "dst": v, "weight": int(wt)})
            neighbor_map[u].add(v)
            neighbor_map[v].add(u)
            node_weighted_degree[u] += int(wt)
            node_weighted_degree[v] += int(wt)

        for node, nbrs in neighbor_map.items():
            prev = prev_neighbors.get(node, set())
            churn = 0.0 if not prev else len(nbrs.symmetric_difference(prev)) / max(1, len(prev))
            node_rows.append(
                {
                    "cycle_order": int(co),
                    "node": node,
                    "degree": float(len(nbrs)),
                    "weighted_degree": float(node_weighted_degree.get(node, 0)),
                    "neighbor_churn": float(churn),
                }
            )
        prev_neighbors = {k: set(v) for k, v in neighbor_map.items()}

    return pd.DataFrame(edge_rows), pd.DataFrame(node_rows)
