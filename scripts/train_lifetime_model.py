#!/usr/bin/env python3
"""Train Random Forest lifetime predictor."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import rq1_metrics
from src.lifetime.model import (
    RFTrainConfig,
    export_feature_importance,
    predict_remaining_lifetime,
    save_model,
    time_split,
    train_rf_model,
)
from src.utils.config import load_config
from src.utils.io import ensure_dir, write_json, write_parquet
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    features = pd.read_parquet(proc_dir / "lifetime_features.parquet")
    features["timestamp_utc"] = pd.to_datetime(features["timestamp_utc"], utc=True)

    train_df, val_df, test_df = time_split(
        features,
        train_ratio=float(cfg["dataset"]["train_split_ratio"]),
        val_ratio=float(cfg["dataset"]["val_split_ratio"]),
    )
    print(
        f"[stage] split done: train={len(train_df)} val={len(val_df)} test={len(test_df)}",
        flush=True,
    )

    model_cfg = RFTrainConfig(
        random_state=int(cfg["lifetime_model"]["random_state"]),
        cv=int(cfg["lifetime_model"]["cv"]),
        n_jobs=int(cfg["lifetime_model"]["n_jobs"]),
        grid=cfg["lifetime_model"]["rf_grid"],
        use_log_target=bool(cfg["lifetime_model"].get("use_log_target", True)),
        use_sample_weight=bool(cfg["lifetime_model"].get("use_sample_weight", True)),
        sample_weight_alpha=float(cfg["lifetime_model"].get("sample_weight_alpha", 0.5)),
        tune_blend_on_val=bool(cfg["lifetime_model"].get("tune_blend_on_val", True)),
    )
    model, feat_cols, search_summary = train_rf_model(train_df, model_cfg, val_df=val_df)
    print(
        f"[stage] RF training done: best_params={search_summary.get('best_params')}",
        flush=True,
    )
    aux = dict(search_summary.get("aux", {}))

    pred_train = predict_remaining_lifetime(model, train_df, feat_cols, aux=aux)
    pred_val = predict_remaining_lifetime(model, val_df, feat_cols, aux=aux) if not val_df.empty else pd.DataFrame()
    pred_test = predict_remaining_lifetime(model, test_df, feat_cols, aux=aux) if not test_df.empty else pd.DataFrame()

    metrics = {
        "train": rq1_metrics(pred_train["true_R_d_seconds"].values, pred_train["predicted_Rhat_d_seconds"].values)
        if not pred_train.empty
        else {},
        "val": rq1_metrics(pred_val["true_R_d_seconds"].values, pred_val["predicted_Rhat_d_seconds"].values)
        if not pred_val.empty
        else {},
        "test": rq1_metrics(pred_test["true_R_d_seconds"].values, pred_test["predicted_Rhat_d_seconds"].values)
        if not pred_test.empty
        else {},
    }

    pred_all = pd.concat([pred_train, pred_val, pred_test], ignore_index=True)
    print(f"[stage] prediction done: rows={len(pred_all)}", flush=True)

    out_pred = Path(cfg["paths"]["results_root"]) / "predictions"
    model_dir = out_pred / "lifetime_model"
    ensure_dir(out_pred)
    ensure_dir(model_dir)

    paths = save_model(model, feat_cols, model_dir, aux=aux)
    write_parquet(pred_all, out_pred / "lifetime_predictions.parquet")

    fi = export_feature_importance(model, feat_cols)
    fi.to_csv(out_pred / "lifetime_feature_importance.csv", index=False)

    summary = {
        "search": {k: v for k, v in search_summary.items() if k != "aux"},
        "metrics": metrics,
        "model_behavior": {
            "use_log_target": bool(aux.get("use_log_target", False)),
            "use_sample_weight": bool(aux.get("use_sample_weight", False)),
            "sample_weight_alpha": float(aux.get("sample_weight_alpha", 0.5)),
            "blend_weight_rf": float(aux.get("blend_weight_rf", 1.0)),
            "blend_weight_stat": float(aux.get("blend_weight_stat", 0.0)),
            "blend_weight_dest": float(aux.get("blend_weight_dest", 0.0)),
            "num_destination_priors": int(len(aux.get("destination_median_R", {}))),
        },
        "model_artifacts": paths,
        "num_train": int(len(train_df)),
        "num_val": int(len(val_df)),
        "num_test": int(len(test_df)),
        "metadata": build_run_metadata(cfg, cwd="."),
    }
    write_json(out_pred / "lifetime_train_summary.json", summary)

    print("Lifetime model training finished")
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
