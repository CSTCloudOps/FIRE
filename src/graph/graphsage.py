"""GraphSAGE-style node encoder for topology snapshots.

This implementation uses self + mean(neighbor) aggregation and trains a
2-layer MLP in a self-supervised next-step prediction setup.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class GraphSAGEConfig:
    num_layers: int = 2
    embedding_dim: int = 16
    epochs: int = 80
    random_state: int = 42
    max_train_samples: int = 200000


class GraphSAGEStyleEncoder:
    def __init__(self, cfg: GraphSAGEConfig) -> None:
        if cfg.num_layers < 2:
            raise ValueError("GraphSAGEStyleEncoder requires num_layers >= 2")
        self.cfg = cfg
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=(cfg.embedding_dim, cfg.embedding_dim),
            activation="relu",
            solver="adam",
            learning_rate_init=0.01,
            alpha=1e-4,
            max_iter=cfg.epochs,
            random_state=cfg.random_state,
        )

    @staticmethod
    def _prepare_cycle_maps(
        node_df: pd.DataFrame,
        edge_df: pd.DataFrame,
    ) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, list[tuple[str, str]]]]:
        node_map_by_cycle: dict[int, dict[str, np.ndarray]] = {}
        for co, sub in node_df.groupby("cycle_order", sort=False):
            feats = {
                r["node"]: np.array(
                    [r["degree"], r["weighted_degree"], r["neighbor_churn"]], dtype=float
                )
                for _, r in sub.iterrows()
            }
            node_map_by_cycle[int(co)] = feats

        edge_map_by_cycle: dict[int, list[tuple[str, str]]] = {}
        for co, sub in edge_df.groupby("cycle_order", sort=False):
            edge_map_by_cycle[int(co)] = list(zip(sub["src"].tolist(), sub["dst"].tolist()))
        return node_map_by_cycle, edge_map_by_cycle

    @staticmethod
    def _build_neighbor_feature_map(
        feat_map: dict[str, np.ndarray],
        edges: list[tuple[str, str]],
    ) -> dict[str, np.ndarray]:
        neighbors: dict[str, list[str]] = defaultdict(list)
        for u, v in edges:
            if u in feat_map and v in feat_map:
                neighbors[u].append(v)
                neighbors[v].append(u)

        neigh_feat: dict[str, np.ndarray] = {}
        for n, f in feat_map.items():
            nbrs = neighbors.get(n, [])
            if not nbrs:
                neigh_feat[n] = np.zeros_like(f)
            else:
                neigh_feat[n] = np.mean([feat_map[x] for x in nbrs], axis=0)
        return neigh_feat

    def fit(self, node_df: pd.DataFrame, edge_df: pd.DataFrame) -> "GraphSAGEStyleEncoder":
        node_map_by_cycle, edge_map_by_cycle = self._prepare_cycle_maps(node_df, edge_df)
        cycles = sorted(node_map_by_cycle.keys())
        if len(cycles) < 2:
            # Not enough temporal supervision; fall back to identity behavior.
            return self

        X_rows: list[np.ndarray] = []
        Y_rows: list[np.ndarray] = []

        for i in range(len(cycles) - 1):
            c = cycles[i]
            c_next = cycles[i + 1]

            cur_map = node_map_by_cycle.get(c, {})
            nxt_map = node_map_by_cycle.get(c_next, {})
            neigh_map = self._build_neighbor_feature_map(
                cur_map,
                edge_map_by_cycle.get(c, []),
            )

            for node, self_feat in cur_map.items():
                if node not in nxt_map:
                    continue
                neigh_feat = neigh_map.get(node, np.zeros_like(self_feat))
                x = np.concatenate([self_feat, neigh_feat])
                y = nxt_map[node]
                X_rows.append(x)
                Y_rows.append(y)

        if not X_rows:
            return self

        X = np.vstack(X_rows)
        Y = np.vstack(Y_rows)

        if len(X) > self.cfg.max_train_samples:
            rng = np.random.default_rng(self.cfg.random_state)
            idx = rng.choice(len(X), size=self.cfg.max_train_samples, replace=False)
            X = X[idx]
            Y = Y[idx]

        Xn = self.scaler_x.fit_transform(X)
        Yn = self.scaler_y.fit_transform(Y)

        self.model.fit(Xn, Yn)
        return self

    def transform(self, node_df: pd.DataFrame, edge_df: pd.DataFrame) -> pd.DataFrame:
        out_rows: list[dict[str, Any]] = []

        node_map_by_cycle, edge_map_by_cycle = self._prepare_cycle_maps(node_df, edge_df)
        for c in sorted(node_map_by_cycle.keys()):
            cur_map = node_map_by_cycle.get(c, {})
            if not cur_map:
                continue
            neigh_map = self._build_neighbor_feature_map(
                cur_map,
                edge_map_by_cycle.get(c, []),
            )

            X_rows: list[np.ndarray] = []
            node_order = list(cur_map.keys())
            for node in node_order:
                self_feat = cur_map[node]
                neigh_feat = neigh_map.get(node, np.zeros_like(self_feat))
                x = np.concatenate([self_feat, neigh_feat])
                X_rows.append(x)

            X = np.vstack(X_rows)
            if hasattr(self.scaler_x, "mean_"):
                Xn = self.scaler_x.transform(X)
            else:
                Xn = X

            emb = self._extract_second_hidden(Xn)
            for i, node in enumerate(node_order):
                row = {"cycle_order": int(c), "node": node, "graphsage_embedding": emb[i].tolist()}
                for j, v in enumerate(emb[i]):
                    row[f"h_{j}"] = float(v)
                out_rows.append(row)

        return pd.DataFrame(out_rows)

    def fit_transform(self, node_df: pd.DataFrame, edge_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(node_df, edge_df).transform(node_df, edge_df)

    def _extract_second_hidden(self, Xn: np.ndarray) -> np.ndarray:
        """Extract the second hidden layer activation from sklearn MLPRegressor."""
        if not hasattr(self.model, "coefs_"):
            # Untrained fallback: simple projection to embedding_dim.
            rng = np.random.default_rng(self.cfg.random_state)
            W = rng.normal(0, 1.0 / max(1, Xn.shape[1]), size=(Xn.shape[1], self.cfg.embedding_dim))
            return np.maximum(0, Xn @ W)

        h = Xn
        # layer0 -> hidden1
        h = np.maximum(0, h @ self.model.coefs_[0] + self.model.intercepts_[0])
        # hidden1 -> hidden2
        h = np.maximum(0, h @ self.model.coefs_[1] + self.model.intercepts_[1])
        return h
