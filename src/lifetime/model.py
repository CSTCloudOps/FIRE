"""Random Forest lifetime predictor training and persistence."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

from src.evaluation.metrics import rq1_metrics
from src.lifetime.features import feature_columns


@dataclass
class RFTrainConfig:
    random_state: int = 42
    cv: int = 3
    n_jobs: int = -1
    grid: dict[str, list[Any]] | None = None
    use_log_target: bool = True
    use_sample_weight: bool = True
    sample_weight_alpha: float = 0.5
    tune_blend_on_val: bool = True


DEFAULT_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [8, 16, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}


def _default_aux() -> dict[str, Any]:
    return {
        "use_log_target": False,
        "use_sample_weight": False,
        "sample_weight_alpha": 0.5,
        "destination_median_R": {},
        "global_median_R": 0.0,
        "blend_weight_rf": 1.0,
        "blend_weight_stat": 0.0,
        "blend_weight_dest": 0.0,
    }


def _series_or_zeros(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(np.zeros(len(df), dtype=float), index=df.index)


def _stable_hash_01(text: str) -> float:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / float(0xFFFFFFFF)


def _augment_feature_frame(
    feature_df: pd.DataFrame,
    destination_median_R: dict[str, float] | None,
    global_median_R: float,
) -> pd.DataFrame:
    df = feature_df.copy()

    age = _series_or_zeros(df, "A_d_seconds").clip(lower=0.0)
    max_life = _series_or_zeros(df, "max_lifetime").clip(lower=0.0)
    min_life = _series_or_zeros(df, "min_lifetime").clip(lower=0.0)
    avg_life = _series_or_zeros(df, "avg_lifetime").clip(lower=0.0)
    std_life = _series_or_zeros(df, "std_lifetime").clip(lower=0.0)
    life_vol = _series_or_zeros(df, "lifetime_volatility_window").clip(lower=0.0)
    path_len = _series_or_zeros(df, "path_length").clip(lower=0.0)
    change_freq = _series_or_zeros(df, "change_frequency_window").clip(lower=0.0)

    df["stat_prior_R"] = np.maximum(0.0, avg_life - age)
    df["age_over_avg_life"] = age / (avg_life + 1.0)
    df["age_over_max_life"] = age / (max_life + 1.0)
    df["life_range"] = np.maximum(0.0, max_life - min_life)
    df["life_cv"] = std_life / (avg_life + 1.0)
    df["log_A_d_seconds"] = np.log1p(age)
    df["log1p_max_lifetime"] = np.log1p(max_life)
    df["log1p_min_lifetime"] = np.log1p(min_life)
    df["log1p_avg_lifetime"] = np.log1p(avg_life)
    df["log1p_std_lifetime"] = np.log1p(std_life)
    df["log1p_lifetime_volatility_window"] = np.log1p(life_vol)
    df["log1p_path_length"] = np.log1p(path_len)
    df["log1p_change_frequency_window"] = np.log1p(change_freq)

    if "path_signature" in df.columns:
        df["path_sig_hash01"] = df["path_signature"].astype(str).apply(_stable_hash_01)

    if "destination" in df.columns:
        prior_map = destination_median_R or {}
        df["dest_prior_median_R"] = (
            df["destination"].astype(str).map(prior_map).fillna(float(global_median_R))
        )
    else:
        df["dest_prior_median_R"] = float(global_median_R)
    df["log1p_dest_prior_median_R"] = np.log1p(df["dest_prior_median_R"].clip(lower=0.0))
    return df


def _build_temporal_cv_splits(df_sorted: pd.DataFrame, cv: int) -> list[tuple[np.ndarray, np.ndarray]] | None:
    if cv <= 1 or df_sorted.empty:
        return None

    ts_unique = sorted(df_sorted["timestamp_utc"].dropna().unique().tolist())
    if len(ts_unique) < cv + 2:
        return None

    block = max(1, len(ts_unique) // (cv + 1))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, cv + 1):
        train_end = min(len(ts_unique), i * block)
        val_end = len(ts_unique) if i == cv else min(len(ts_unique), (i + 1) * block)
        if val_end <= train_end:
            continue

        train_ts = set(ts_unique[:train_end])
        val_ts = set(ts_unique[train_end:val_end])
        train_idx = df_sorted.index[df_sorted["timestamp_utc"].isin(train_ts)].to_numpy()
        val_idx = df_sorted.index[df_sorted["timestamp_utc"].isin(val_ts)].to_numpy()
        if len(train_idx) == 0 or len(val_idx) == 0:
            continue
        splits.append((train_idx, val_idx))

    if len(splits) < 2:
        return None
    return splits


def _normalize_blend_weights(w_rf: float, w_stat: float, w_dest: float) -> tuple[float, float, float]:
    s = max(1e-12, w_rf + w_stat + w_dest)
    return (w_rf / s, w_stat / s, w_dest / s)


def _raw_rf_prediction(
    model: RandomForestRegressor,
    feature_df: pd.DataFrame,
    feature_cols: list[str],
    use_log_target: bool,
) -> np.ndarray:
    X = feature_df.reindex(columns=feature_cols, fill_value=0.0).fillna(0.0).values
    pred = model.predict(X)
    if use_log_target:
        pred = np.expm1(pred)
    return np.maximum(0.0, pred)


def _tune_blend_weights(
    model: RandomForestRegressor,
    val_aug_df: pd.DataFrame,
    feature_cols: list[str],
    use_log_target: bool,
) -> tuple[float, float, float, dict[str, float] | None]:
    if val_aug_df.empty or "R_d_seconds" not in val_aug_df.columns:
        return 1.0, 0.0, 0.0, None

    y_true = pd.to_numeric(val_aug_df["R_d_seconds"], errors="coerce").fillna(0.0).values
    pred_rf = _raw_rf_prediction(model, val_aug_df, feature_cols, use_log_target=use_log_target)
    pred_stat = _series_or_zeros(val_aug_df, "stat_prior_R").values
    pred_dest = _series_or_zeros(val_aug_df, "dest_prior_median_R").values

    base_metrics = rq1_metrics(y_true, pred_rf)
    best = (
        base_metrics["Avg.RE"] - 0.3 * base_metrics["RE@1.0"] - 0.2 * base_metrics["RE@0.5"],
        (1.0, 0.0, 0.0),
        base_metrics,
    )

    for w_rf in [0.7, 0.8, 0.9, 1.0]:
        for w_stat in [0.0, 0.05, 0.1, 0.15, 0.2]:
            w_dest = 1.0 - w_rf - w_stat
            if w_dest < 0.0 or w_dest > 0.2:
                continue
            wr, ws, wd = _normalize_blend_weights(w_rf, w_stat, w_dest)
            pred = np.maximum(0.0, wr * pred_rf + ws * pred_stat + wd * pred_dest)
            met = rq1_metrics(y_true, pred)
            score = met["Avg.RE"] - 0.3 * met["RE@1.0"] - 0.2 * met["RE@0.5"]
            if score < best[0]:
                best = (score, (wr, ws, wd), met)

    wr, ws, wd = best[1]
    return wr, ws, wd, best[2]


def time_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ts_sorted = sorted(df["timestamp_utc"].dropna().unique().tolist())
    n = len(ts_sorted)
    if n < 5:
        return df, pd.DataFrame(columns=df.columns), pd.DataFrame(columns=df.columns)

    i_train = max(1, int(n * train_ratio))
    i_val = max(i_train + 1, int(n * (train_ratio + val_ratio)))
    t_train = ts_sorted[:i_train]
    t_val = ts_sorted[i_train:i_val]
    t_test = ts_sorted[i_val:]

    train_df = df[df["timestamp_utc"].isin(t_train)].copy()
    val_df = df[df["timestamp_utc"].isin(t_val)].copy()
    test_df = df[df["timestamp_utc"].isin(t_test)].copy()
    return train_df, val_df, test_df


def train_rf_model(
    train_df: pd.DataFrame,
    cfg: RFTrainConfig,
    val_df: pd.DataFrame | None = None,
) -> tuple[RandomForestRegressor, list[str], dict[str, Any]]:
    if train_df.empty:
        raise ValueError("train_df is empty")

    global_median_R = float(pd.to_numeric(train_df["R_d_seconds"], errors="coerce").median())
    destination_median_R = (
        train_df.groupby("destination")["R_d_seconds"].median().astype(float).to_dict()
        if "destination" in train_df.columns
        else {}
    )

    train_aug = _augment_feature_frame(train_df, destination_median_R, global_median_R)
    train_aug = train_aug.sort_values(["timestamp_utc", "destination"]).reset_index(drop=True)

    feats = feature_columns(train_aug)
    X = train_aug[feats].fillna(0.0).values
    y_raw = pd.to_numeric(train_aug["R_d_seconds"], errors="coerce").fillna(0.0).clip(lower=0.0).values
    y = np.log1p(y_raw) if cfg.use_log_target else y_raw

    sample_weight = None
    if cfg.use_sample_weight:
        sample_weight = 1.0 / np.power(1.0 + y_raw, float(cfg.sample_weight_alpha))

    base = RandomForestRegressor(random_state=cfg.random_state)
    grid = cfg.grid or DEFAULT_GRID

    num_combos = 1
    for _, values in grid.items():
        if isinstance(values, list):
            num_combos *= len(values)
        else:
            num_combos *= 1

    cv_splits = _build_temporal_cv_splits(train_aug, int(cfg.cv))
    cv_used: int | list[tuple[np.ndarray, np.ndarray]] = cv_splits if cv_splits is not None else max(2, int(cfg.cv))

    if num_combos <= 1:
        params = {k: (v[0] if isinstance(v, list) else v) for k, v in grid.items()}
        model = RandomForestRegressor(random_state=cfg.random_state, **params)
        if sample_weight is not None:
            model.fit(X, y, sample_weight=sample_weight)
        else:
            model.fit(X, y)
        best_params = params
        best_score = None
        grid_used = False
    else:
        search = GridSearchCV(
            estimator=base,
            param_grid=grid,
            cv=cv_used,
            n_jobs=cfg.n_jobs,
            scoring="neg_mean_absolute_error",
            verbose=0,
        )
        if sample_weight is not None:
            search.fit(X, y, sample_weight=sample_weight)
        else:
            search.fit(X, y)
        model = search.best_estimator_
        best_params = search.best_params_
        best_score = float(search.best_score_)
        grid_used = True

    val_aug = pd.DataFrame()
    if val_df is not None and not val_df.empty:
        val_aug = _augment_feature_frame(val_df, destination_median_R, global_median_R)

    w_rf, w_stat, w_dest = 1.0, 0.0, 0.0
    blend_val_metrics = None
    if cfg.tune_blend_on_val and not val_aug.empty:
        w_rf, w_stat, w_dest, blend_val_metrics = _tune_blend_weights(
            model=model,
            val_aug_df=val_aug,
            feature_cols=feats,
            use_log_target=cfg.use_log_target,
        )

    aux = {
        "use_log_target": bool(cfg.use_log_target),
        "use_sample_weight": bool(cfg.use_sample_weight),
        "sample_weight_alpha": float(cfg.sample_weight_alpha),
        "destination_median_R": destination_median_R,
        "global_median_R": global_median_R,
        "blend_weight_rf": float(w_rf),
        "blend_weight_stat": float(w_stat),
        "blend_weight_dest": float(w_dest),
    }
    summary = {
        "grid_search_used": grid_used,
        "best_params": best_params,
        "best_score_neg_mae": best_score,
        "cv_strategy": "temporal" if cv_splits is not None else "default",
        "blend_val_metrics": blend_val_metrics,
        "aux": aux,
    }
    return model, feats, summary


def save_model(
    model: RandomForestRegressor,
    feature_cols: list[str],
    out_dir: str | Path,
    aux: dict[str, Any] | None = None,
) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "lifetime_rf.joblib"
    feat_path = out / "lifetime_features.joblib"
    aux_path = out / "lifetime_aux.joblib"
    joblib.dump(model, model_path)
    joblib.dump(feature_cols, feat_path)
    joblib.dump(aux or _default_aux(), aux_path)
    return {
        "model_path": str(model_path),
        "feature_path": str(feat_path),
        "aux_path": str(aux_path),
    }


def load_model(
    model_path: str | Path,
    feature_path: str | Path,
    aux_path: str | Path | None = None,
) -> tuple[RandomForestRegressor, list[str], dict[str, Any]]:
    model = joblib.load(model_path)
    feats = joblib.load(feature_path)

    aux = _default_aux()
    if aux_path is None:
        aux_candidate = Path(model_path).with_name("lifetime_aux.joblib")
    else:
        aux_candidate = Path(aux_path)
    if aux_candidate.exists():
        loaded = joblib.load(aux_candidate)
        if isinstance(loaded, dict):
            aux.update(loaded)
    return model, feats, aux


def predict_remaining_lifetime(
    model: RandomForestRegressor,
    feature_df: pd.DataFrame,
    feature_cols: list[str],
    aux: dict[str, Any] | None = None,
) -> pd.DataFrame:
    state = _default_aux()
    if isinstance(aux, dict):
        state.update(aux)

    augmented = _augment_feature_frame(
        feature_df=feature_df,
        destination_median_R=state.get("destination_median_R", {}),
        global_median_R=float(state.get("global_median_R", 0.0)),
    )

    pred_rf = _raw_rf_prediction(
        model=model,
        feature_df=augmented,
        feature_cols=feature_cols,
        use_log_target=bool(state.get("use_log_target", False)),
    )

    w_rf, w_stat, w_dest = _normalize_blend_weights(
        float(state.get("blend_weight_rf", 1.0)),
        float(state.get("blend_weight_stat", 0.0)),
        float(state.get("blend_weight_dest", 0.0)),
    )
    pred_stat = _series_or_zeros(augmented, "stat_prior_R").values
    pred_dest = _series_or_zeros(augmented, "dest_prior_median_R").values
    pred = np.maximum(0.0, w_rf * pred_rf + w_stat * pred_stat + w_dest * pred_dest)

    out = feature_df[["destination", "timestamp_utc", "cycle_order", "instance_id", "Delta_d_seconds"]].copy()
    out["predicted_Rhat_d_seconds"] = pred
    out["true_R_d_seconds"] = feature_df.get("R_d_seconds", np.nan)
    return out


def export_feature_importance(
    model: RandomForestRegressor,
    feature_cols: list[str],
) -> pd.DataFrame:
    imp = model.feature_importances_
    return pd.DataFrame({"feature": feature_cols, "importance": imp}).sort_values(
        "importance",
        ascending=False,
    )
