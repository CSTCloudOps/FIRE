#!/usr/bin/env python3
"""Run offline lifetime inference with saved model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import pandas as pd

from src.lifetime.model import load_model
from src.lifetime.inference import run_lifetime_inference
from src.utils.config import load_config
from src.utils.io import ensure_dir, write_parquet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model-dir", default="results/predictions/lifetime_model")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    feat_df = pd.read_parquet(proc_dir / "lifetime_features.parquet")

    model_dir = Path(args.model_dir)
    model, feat_cols, aux = load_model(
        model_dir / "lifetime_rf.joblib",
        model_dir / "lifetime_features.joblib",
        model_dir / "lifetime_aux.joblib",
    )

    pred_df = run_lifetime_inference(model, feat_df, feat_cols, aux=aux)

    out = Path(cfg["paths"]["results_root"]) / "predictions"
    ensure_dir(out)
    write_parquet(pred_df, out / "lifetime_predictions_inference.parquet")
    print(f"Saved inference predictions to {out / 'lifetime_predictions_inference.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
