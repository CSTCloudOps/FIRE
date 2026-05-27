"""Temporal signal encoding for node-level RTT histories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TemporalEncoderConfig:
    mode: str = "transformer"
    fallback_mode: str = "lite"
    history_len: int = 12
    d_model: int = 32
    nhead: int = 4
    num_layers: int = 2
    random_state: int = 42


class TemporalSignalEncoder:
    """Encode RTT histories z_v(t) with transformer (if available) or lite fallback."""

    def __init__(self, cfg: TemporalEncoderConfig):
        self.cfg = cfg
        self.used_mode = cfg.mode
        self._torch_model = None
        self._torch_device = None

    def fit_transform(self, node_signal_df: pd.DataFrame) -> pd.DataFrame:
        if node_signal_df.empty:
            return pd.DataFrame(columns=["cycle_order", "node", "temporal_embedding"])

        seq_df = self._build_sequences(node_signal_df)
        if seq_df.empty:
            return pd.DataFrame(columns=["cycle_order", "node", "temporal_embedding"])

        if self.cfg.mode == "transformer":
            try:
                return self._fit_transform_transformer(seq_df)
            except Exception:
                self.used_mode = self.cfg.fallback_mode
                return self._fit_transform_lite(seq_df)

        self.used_mode = "lite"
        return self._fit_transform_lite(seq_df)

    def _build_sequences(self, node_signal_df: pd.DataFrame) -> pd.DataFrame:
        df = node_signal_df.sort_values(["node", "cycle_order"]).copy()
        rows: list[dict[str, Any]] = []
        L = self.cfg.history_len

        for node, grp in df.groupby("node", sort=False):
            grp = grp.sort_values("cycle_order")
            values = grp["rtt_ms"].astype(float).tolist()
            cycles = grp["cycle_order"].astype(int).tolist()
            for i in range(len(values)):
                start = max(0, i - L + 1)
                hist = values[start : i + 1]
                if len(hist) < L:
                    hist = [hist[0]] * (L - len(hist)) + hist
                rows.append(
                    {
                        "cycle_order": cycles[i],
                        "node": node,
                        "sequence": hist,
                        "target_next": values[i + 1] if i + 1 < len(values) else values[i],
                    }
                )
        return pd.DataFrame(rows)

    def _fit_transform_lite(self, seq_df: pd.DataFrame) -> pd.DataFrame:
        out: list[dict[str, Any]] = []
        for _, row in seq_df.iterrows():
            seq = np.array(row["sequence"], dtype=float)
            x = np.arange(len(seq), dtype=float)
            slope = float(np.polyfit(x, seq, 1)[0]) if len(seq) > 1 else 0.0
            emb = np.array(
                [
                    seq[-1],
                    float(seq.mean()),
                    float(seq.std()),
                    float(seq.min()),
                    float(seq.max()),
                    slope,
                ],
                dtype=float,
            )
            out.append(
                {
                    "cycle_order": int(row["cycle_order"]),
                    "node": row["node"],
                    "temporal_embedding": emb.tolist(),
                    **{f"z_{i}": float(v) for i, v in enumerate(emb)},
                }
            )
        return pd.DataFrame(out)

    def _fit_transform_transformer(self, seq_df: pd.DataFrame) -> pd.DataFrame:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.cfg.random_state)
        np.random.seed(self.cfg.random_state)

        class TinyTransformer(nn.Module):
            def __init__(self, d_model: int, nhead: int, num_layers: int):
                super().__init__()
                self.in_proj = nn.Linear(1, d_model)
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_model * 2,
                    dropout=0.1,
                    batch_first=True,
                    activation="relu",
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
                self.head = nn.Linear(d_model, 1)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                h = self.in_proj(x)
                z = self.encoder(h)
                pooled = z.mean(dim=1)
                y = self.head(pooled).squeeze(-1)
                return pooled, y

        X = np.array(seq_df["sequence"].tolist(), dtype=np.float32)
        y = np.array(seq_df["target_next"].tolist(), dtype=np.float32)

        # Normalize for stable optimization.
        x_mean, x_std = X.mean(), max(1e-6, X.std())
        y_mean, y_std = y.mean(), max(1e-6, y.std())
        Xn = (X - x_mean) / x_std
        yn = (y - y_mean) / y_std

        device = "cpu"
        model = TinyTransformer(
            d_model=self.cfg.d_model,
            nhead=self.cfg.nhead,
            num_layers=self.cfg.num_layers,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        batch_size = 256
        X_tensor = torch.from_numpy(Xn).to(device).unsqueeze(-1)
        y_tensor = torch.from_numpy(yn).to(device)

        model.train()
        for _ in range(12):
            perm = torch.randperm(X_tensor.shape[0])
            for i in range(0, X_tensor.shape[0], batch_size):
                idx = perm[i : i + batch_size]
                xb = X_tensor[idx]
                yb = y_tensor[idx]
                _, pred = model(xb)
                loss = loss_fn(pred, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            pooled, _ = model(X_tensor)
            emb = pooled.cpu().numpy()

        out: list[dict[str, Any]] = []
        for i, row in seq_df.reset_index(drop=True).iterrows():
            vec = emb[i]
            payload = {
                "cycle_order": int(row["cycle_order"]),
                "node": row["node"],
                "temporal_embedding": vec.tolist(),
            }
            for j, v in enumerate(vec):
                payload[f"z_{j}"] = float(v)
            out.append(payload)

        return pd.DataFrame(out)
