"""Deterministic multi-horizon, multi-fold LightGBM trainer with native .txt export."""

from pathlib import Path
import time
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from research_core.config import (
    ACTUAL_COL,
    CAUSAL_INPUT_COL,
    EXOGENOUS_FORBIDDEN_FEATURE_COLS,
    HORIZONS_HOURS,
    LGBM_EARLY_STOPPING_ROUNDS,
    LGBM_NUM_BOOST_ROUND,
    LGBM_PARAMS,
    MODELS_DIR,
    OFFICIAL_FORECAST_REF_COL,
    TIMESTAMP_COL,
)
from research_core.data.fetch_carbon import parse_utc_timestamp
from research_core.features.causal_features import (
    ALL_FEATURE_COLUMNS,
    get_seasonal_expanding_splits,
    slice_purged_split,
)
from research_core.models.baselines import (
    align_official_forecast_ref,
    compute_causal_baselines,
)


def validate_feature_columns(feature_cols: Sequence[str]) -> list[str]:
    """Runtime guard ensuring no target, timestamp, or exogenous forecast leaks into X."""
    cols = list(feature_cols)
    if not cols:
        raise ValueError("feature_cols must be non-empty")

    forbidden_exact = {
        *EXOGENOUS_FORBIDDEN_FEATURE_COLS,
        ACTUAL_COL,
        CAUSAL_INPUT_COL,
        TIMESTAMP_COL,
        "timestamp_to_utc",
    }
    bad = [
        col
        for col in cols
        if col in forbidden_exact
        or col.startswith("target_")
        or col.startswith("target_ts_")
    ]
    if bad:
        raise ValueError(
            f"Forbidden non-causal/target column(s) in feature_cols: {bad}"
        )
    return cols


def train_single_lgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    *,
    params: dict[str, Any] | None = None,
    num_boost_round: int = LGBM_NUM_BOOST_ROUND,
    early_stopping_rounds: int = LGBM_EARLY_STOPPING_ROUNDS,
) -> tuple[lgb.Booster, dict[str, Any]]:
    """Train a deterministic LightGBM regressor with early stopping strictly on val_df."""
    validated_cols = validate_feature_columns(feature_cols)
    if train_df.empty or val_df.empty:
        raise ValueError("train_df and val_df must both be non-empty")

    x_train = train_df[validated_cols].to_numpy(dtype=np.float64)
    y_train = pd.to_numeric(train_df[target_col], errors="coerce").to_numpy(
        dtype=np.float64
    )
    x_val = val_df[validated_cols].to_numpy(dtype=np.float64)
    y_val = pd.to_numeric(val_df[target_col], errors="coerce").to_numpy(
        dtype=np.float64
    )

    if np.isnan(y_train).any() or np.isnan(y_val).any():
        raise ValueError(f"Target column '{target_col}' contains NaN in train/val")

    train_set = lgb.Dataset(x_train, label=y_train, feature_name=validated_cols)
    val_set = lgb.Dataset(
        x_val, label=y_val, reference=train_set, feature_name=validated_cols
    )
    effective_params = dict(LGBM_PARAMS if params is None else params)

    t0 = time.perf_counter()
    booster = lgb.train(
        effective_params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)
        ],
    )
    train_seconds = time.perf_counter() - t0

    best_iter = booster.best_iteration if booster.best_iteration and booster.best_iteration > 0 else num_boost_round
    val_pred = np.asarray(
        booster.predict(x_val, num_iteration=best_iter), dtype=np.float64
    )
    val_err = y_val - val_pred

    importances = booster.feature_importance(importance_type="gain")
    gain_importance = {
        col: float(val) for col, val in zip(validated_cols, importances)
    }

    meta: dict[str, Any] = {
        "train_seconds": float(train_seconds),
        "best_iteration": int(best_iter),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "val_mae": float(np.mean(np.abs(val_err))),
        "val_p10_err": float(np.quantile(val_err, 0.10)),
        "val_p90_err": float(np.quantile(val_err, 0.90)),
        "val_q90_abs_err": float(np.quantile(np.abs(val_err), 0.90)),
        "gain_importance": gain_importance,
    }
    return booster, meta


def measure_inference_latency_ms(
    booster: lgb.Booster,
    x_test: pd.DataFrame | np.ndarray,
    *,
    best_iteration: int | None = None,
    n_single_samples: int = 100,
) -> dict[str, float]:
    """Measure batch and median single-sample LightGBM inference latency in ms."""
    x_arr = (
        x_test.to_numpy(dtype=np.float64)
        if isinstance(x_test, pd.DataFrame)
        else np.asarray(x_test, dtype=np.float64)
    )
    if len(x_arr) == 0:
        return {
            "batch_total_ms": 0.0,
            "batch_per_sample_ms": 0.0,
            "median_single_sample_ms": 0.0,
        }

    num_iter = best_iteration if best_iteration and best_iteration > 0 else None

    t_batch0 = time.perf_counter()
    _ = booster.predict(x_arr, num_iteration=num_iter)
    batch_total_ms = (time.perf_counter() - t_batch0) * 1000.0
    batch_per_sample_ms = batch_total_ms / float(len(x_arr))

    sample_count = min(n_single_samples, len(x_arr))
    indices = np.linspace(0, len(x_arr) - 1, num=sample_count, dtype=int)
    single_timings_ms: list[float] = []
    for idx in indices:
        row_arr = x_arr[idx : idx + 1]
        t0 = time.perf_counter()
        _ = booster.predict(row_arr, num_iteration=num_iter)
        single_timings_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "batch_total_ms": float(batch_total_ms),
        "batch_per_sample_ms": float(batch_per_sample_ms),
        "median_single_sample_ms": float(np.median(single_timings_ms)),
    }


def train_all_seasonal_models(
    features_df: pd.DataFrame,
    *,
    models_dir: Path = MODELS_DIR,
    save_models: bool = True,
    feature_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train 4 seasonal folds x 5 horizons (20 LightGBM models) and produce Year-2 predictions."""
    selected_cols = validate_feature_columns(
        ALL_FEATURE_COLUMNS if feature_cols is None else feature_cols
    )
    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)

    baselines_df = compute_causal_baselines(features_df)
    official_ref_df = align_official_forecast_ref(features_df)
    ts_all = pd.to_datetime(features_df[TIMESTAMP_COL], utc=True)

    fold_frames: list[pd.DataFrame] = []
    model_records: list[dict[str, Any]] = []
    val_bands: dict[str, dict[str, dict[str, float]]] = {}
    gain_totals: dict[str, float] = {col: 0.0 for col in selected_cols}

    for split in get_seasonal_expanding_splits():
        if split.test_start_utc is None or split.test_end_utc is None:
            continue
        test_start = pd.Timestamp(parse_utc_timestamp(split.test_start_utc))
        test_end = pd.Timestamp(parse_utc_timestamp(split.test_end_utc))
        test_mask = (ts_all >= test_start) & (ts_all < test_end)
        fold_test_df = features_df.loc[test_mask].copy()
        fold_baselines = baselines_df.loc[test_mask]
        fold_official = official_ref_df.loc[test_mask]

        fold_columns: dict[str, Any] = {
            TIMESTAMP_COL: pd.to_datetime(fold_test_df[TIMESTAMP_COL], utc=True),
            "fold": [split.name] * len(fold_test_df),
            ACTUAL_COL: pd.to_numeric(
                fold_test_df[ACTUAL_COL], errors="coerce"
            ).to_numpy(dtype=np.float64),
        }
        if OFFICIAL_FORECAST_REF_COL in fold_test_df.columns:
            fold_columns[OFFICIAL_FORECAST_REF_COL] = pd.to_numeric(
                fold_test_df[OFFICIAL_FORECAST_REF_COL], errors="coerce"
            ).to_numpy(dtype=np.float64)

        x_test_arr = fold_test_df[selected_cols].to_numpy(dtype=np.float64)
        val_bands[split.name] = {}

        for horizon_h in HORIZONS_HOURS:
            target_col = f"target_{horizon_h}h"
            sliced = slice_purged_split(
                features_df, split, horizon_h, drop_na_targets=True
            )
            booster, meta = train_single_lgbm(
                sliced["train"],
                sliced["val"],
                selected_cols,
                target_col,
            )

            model_rel_path: str | None = None
            if save_models:
                model_path = models_dir / f"lgbm_{split.name}_h{horizon_h}h.txt"
                booster.save_model(str(model_path))
                model_rel_path = model_path.name

            best_iter = meta["best_iteration"]
            lgbm_preds = np.asarray(
                booster.predict(x_test_arr, num_iteration=best_iter), dtype=np.float64
            )
            latency = measure_inference_latency_ms(
                booster, x_test_arr, best_iteration=best_iter
            )

            fold_columns[f"actual_{horizon_h}h"] = pd.to_numeric(
                fold_test_df[target_col], errors="coerce"
            ).to_numpy(dtype=np.float64)
            fold_columns[f"lgbm_{horizon_h}h"] = lgbm_preds
            fold_columns[f"persistence_{horizon_h}h"] = fold_baselines[
                f"persistence_{horizon_h}h"
            ].to_numpy(dtype=np.float64)
            fold_columns[f"seasonal_naive_24h_{horizon_h}h"] = fold_baselines[
                f"seasonal_naive_24h_{horizon_h}h"
            ].to_numpy(dtype=np.float64)
            fold_columns[f"rolling_mean_24h_{horizon_h}h"] = fold_baselines[
                f"rolling_mean_24h_{horizon_h}h"
            ].to_numpy(dtype=np.float64)
            fold_columns[f"official_forecast_ref_{horizon_h}h"] = fold_official[
                f"official_forecast_ref_{horizon_h}h"
            ].to_numpy(dtype=np.float64)

            val_bands[split.name][f"{horizon_h}h"] = {
                "val_p10_err": meta["val_p10_err"],
                "val_p90_err": meta["val_p90_err"],
                "val_q90_abs_err": meta["val_q90_abs_err"],
            }

            for feat_name, gain_val in meta["gain_importance"].items():
                gain_totals[feat_name] = gain_totals.get(feat_name, 0.0) + gain_val

            model_records.append(
                {
                    "fold": split.name,
                    "horizon_hours": horizon_h,
                    "model_file": model_rel_path,
                    "train_rows": meta["train_rows"],
                    "val_rows": meta["val_rows"],
                    "test_rows": int(len(fold_test_df)),
                    "best_iteration": best_iter,
                    "val_mae": meta["val_mae"],
                    "train_seconds": meta["train_seconds"],
                    "batch_total_ms": latency["batch_total_ms"],
                    "batch_per_sample_ms": latency["batch_per_sample_ms"],
                    "median_single_sample_ms": latency["median_single_sample_ms"],
                }
            )

        fold_frames.append(pd.DataFrame(fold_columns, index=fold_test_df.index))

    test_predictions_df = (
        pd.concat(fold_frames, ignore_index=True)
        .sort_values(TIMESTAMP_COL)
        .reset_index(drop=True)
    )

    total_train_seconds = float(sum(rec["train_seconds"] for rec in model_records))
    model_count = len(model_records)
    mean_gain = [
        {"feature": feat, "mean_gain": round(total / max(1, model_count), 4)}
        for feat, total in sorted(
            gain_totals.items(), key=lambda kv: (-kv[1], kv[0])
        )
    ]

    telemetry: dict[str, Any] = {
        "model_count": model_count,
        "feature_count": len(selected_cols),
        "feature_columns": selected_cols,
        "total_train_seconds": total_train_seconds,
        "mean_model_train_seconds": (
            total_train_seconds / model_count if model_count > 0 else 0.0
        ),
        "median_single_sample_inference_ms": (
            float(np.median([rec["median_single_sample_ms"] for rec in model_records]))
            if model_records
            else 0.0
        ),
        "mean_batch_per_sample_ms": (
            float(np.mean([rec["batch_per_sample_ms"] for rec in model_records]))
            if model_records
            else 0.0
        ),
        "val_error_bands": val_bands,
        "feature_importance": mean_gain,
        "models": model_records,
    }
    return test_predictions_df, telemetry
