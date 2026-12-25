"""Strictly causal feature engineering, pure multi-horizon targets, and purged splits."""

from dataclasses import dataclass
from datetime import timedelta
import json
import math
from pathlib import Path
from typing import Any, Final, Sequence

import numpy as np
import pandas as pd

from research_core.config import (
    ACTUAL_COL,
    CAUSAL_INPUT_COL,
    FEATURES_PARQUET_PATH,
    HORIZONS_HOURS,
    HORIZON_STEPS,
    INTERVAL_MINUTES,
    OFFICIAL_FORECAST_REF_COL,
    SEASONAL_FOLDS,
    SEASONAL_VAL_DAYS,
    SPLIT_MANIFEST_PATH,
    TIMESTAMP_COL,
    WARMUP_END_UTC,
    WARMUP_STEPS,
    YEAR1_TRAIN_END_UTC,
    YEAR1_VAL_END_UTC,
)
from research_core.data.fetch_carbon import format_api_utc, parse_utc_timestamp

_LAG_STEPS: Final[tuple[int, ...]] = (0, 1, 2, 6, 12, 24, 48, 96, 336)
_ROLLING_SPECS: Final[tuple[tuple[int, str], ...]] = (
    (6, "3h"),
    (12, "6h"),
    (24, "12h"),
    (48, "24h"),
    (336, "168h"),
)
_DELTA_STEPS: Final[tuple[int, ...]] = (1, 2, 6, 48, 336)

FEATURE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "cyclical_time": (
        "tod_sin",
        "tod_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "is_weekend",
    ),
    "past_lags": tuple(f"lag_{step}" for step in _LAG_STEPS),
    "causal_rolling": tuple(
        f"roll_{stat}_{label}"
        for _, label in _ROLLING_SPECS
        for stat in ("mean", "std", "min", "max")
    ),
    "first_order_deltas": tuple(f"delta_{step}" for step in _DELTA_STEPS),
    "imputation_flags": (
        "is_actual_missing",
        "is_causal_imputed",
        "steps_since_last_actual",
    ),
}

ALL_FEATURE_COLUMNS: Final[tuple[str, ...]] = tuple(
    col for group_cols in FEATURE_GROUPS.values() for col in group_cols
)


def get_feature_columns(exclude_groups: Sequence[str] | None = None) -> list[str]:
    """Return ordered feature column names, optionally excluding named groups."""
    excluded = set(exclude_groups or ())
    unknown = excluded - set(FEATURE_GROUPS.keys())
    if unknown:
        raise ValueError(f"Unknown feature group(s): {sorted(unknown)}")
    return [
        col
        for group_name, cols in FEATURE_GROUPS.items()
        if group_name not in excluded
        for col in cols
    ]


def _validate_uniform_utc_grid(df: pd.DataFrame) -> None:
    """Validate that input DataFrame has a sorted, duplicate-free 30-min UTC grid."""
    required = (
        TIMESTAMP_COL,
        ACTUAL_COL,
        CAUSAL_INPUT_COL,
        "is_actual_missing",
        "is_causal_imputed",
        "steps_since_last_actual",
    )
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {missing_cols}")

    if df.empty:
        raise ValueError("Cannot build features on an empty DataFrame")

    ts = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    if not ts.is_monotonic_increasing or not ts.is_unique:
        raise ValueError(
            f"Column '{TIMESTAMP_COL}' must be strictly increasing without duplicates"
        )

    if len(ts) >= 2:
        expected_delta = pd.Timedelta(minutes=INTERVAL_MINUTES)
        deltas = ts.diff().iloc[1:]
        if not bool((deltas == expected_delta).all()):
            raise ValueError(
                f"Column '{TIMESTAMP_COL}' must be uniformly spaced by {INTERVAL_MINUTES} minutes"
            )


def build_causal_features_and_targets(processed_df: pd.DataFrame) -> pd.DataFrame:
    """Construct strictly causal features and unimputed multi-horizon targets."""
    _validate_uniform_utc_grid(processed_df)

    df = processed_df.copy()
    ts = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    causal_series = pd.to_numeric(df[CAUSAL_INPUT_COL], errors="coerce").astype(
        "float64"
    )
    raw_actual = pd.to_numeric(df[ACTUAL_COL], errors="coerce").astype("float64")

    columns: dict[str, Any] = {
        TIMESTAMP_COL: ts,
        "timestamp_to_utc": (
            pd.to_datetime(df["timestamp_to_utc"], utc=True)
            if "timestamp_to_utc" in df.columns
            else ts + pd.Timedelta(minutes=INTERVAL_MINUTES)
        ),
        ACTUAL_COL: raw_actual,
    }
    if OFFICIAL_FORECAST_REF_COL in df.columns:
        columns[OFFICIAL_FORECAST_REF_COL] = pd.to_numeric(
            df[OFFICIAL_FORECAST_REF_COL], errors="coerce"
        ).astype("float64")

    # 1. Cyclical temporal encodings (purely a function of current timestamp t)
    minutes_of_day = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(dtype=np.float64)
    tod_angle = (2.0 * math.pi) * (minutes_of_day / 1440.0)
    dow = ts.dt.dayofweek.to_numpy(dtype=np.float64)
    dow_angle = (2.0 * math.pi) * (dow / 7.0)
    doy = (ts.dt.dayofyear - 1).to_numpy(dtype=np.float64)
    doy_angle = (2.0 * math.pi) * (doy / 366.0)

    columns["tod_sin"] = np.sin(tod_angle)
    columns["tod_cos"] = np.cos(tod_angle)
    columns["dow_sin"] = np.sin(dow_angle)
    columns["dow_cos"] = np.cos(dow_angle)
    columns["doy_sin"] = np.sin(doy_angle)
    columns["doy_cos"] = np.cos(doy_angle)
    columns["is_weekend"] = (dow >= 5.0).astype("int8")

    # 2. Past lags (strictly causal shift >= 0 on actual_causal_input)
    for step in _LAG_STEPS:
        columns[f"lag_{step}"] = causal_series.shift(step).to_numpy(dtype=np.float64)

    # 3. Causal rolling statistics (strictly right-aligned, center=False)
    for window, label in _ROLLING_SPECS:
        min_periods = max(2, window // 2)
        roller = causal_series.rolling(
            window=window, min_periods=min_periods, center=False
        )
        columns[f"roll_mean_{label}"] = roller.mean().to_numpy(dtype=np.float64)
        columns[f"roll_std_{label}"] = roller.std(ddof=0).to_numpy(dtype=np.float64)
        columns[f"roll_min_{label}"] = roller.min().to_numpy(dtype=np.float64)
        columns[f"roll_max_{label}"] = roller.max().to_numpy(dtype=np.float64)

    # 4. First-order causal deltas
    for step in _DELTA_STEPS:
        columns[f"delta_{step}"] = (causal_series - causal_series.shift(step)).to_numpy(
            dtype=np.float64
        )

    # 5. Causal missingness / imputation metadata flags
    columns["is_actual_missing"] = (
        pd.to_numeric(df["is_actual_missing"], errors="coerce")
        .fillna(1)
        .astype("int8")
        .to_numpy()
    )
    columns["is_causal_imputed"] = (
        pd.to_numeric(df["is_causal_imputed"], errors="coerce")
        .fillna(0)
        .astype("int8")
        .to_numpy()
    )
    columns["steps_since_last_actual"] = pd.to_numeric(
        df["steps_since_last_actual"], errors="coerce"
    ).to_numpy(dtype=np.float64)

    # Pure ground-truth multi-horizon targets (NEVER imputed from actual_causal_input)
    for horizon_h in HORIZONS_HOURS:
        steps_ahead = HORIZON_STEPS[horizon_h]
        columns[f"target_{horizon_h}h"] = raw_actual.shift(-steps_ahead).to_numpy(
            dtype=np.float64
        )
        columns[f"target_ts_{horizon_h}h"] = ts + pd.Timedelta(hours=horizon_h)

    return pd.DataFrame(columns, index=df.index)


@dataclass(frozen=True)
class SplitSpec:
    """Chronological, horizon-purged Train / Val / Test split specification."""

    name: str
    train_start_utc: str
    val_start_utc: str
    val_end_utc: str
    test_start_utc: str | None = None
    test_end_utc: str | None = None


def get_primary_year1_split() -> SplitSpec:
    """Return the primary Year-1 split (10m Train after 7d warmup / 2m Val)."""
    return SplitSpec(
        name="year1_primary",
        train_start_utc=WARMUP_END_UTC,
        val_start_utc=YEAR1_TRAIN_END_UTC,
        val_end_utc=YEAR1_VAL_END_UTC,
        test_start_utc=None,
        test_end_utc=None,
    )


def get_seasonal_expanding_splits() -> list[SplitSpec]:
    """Return the 4 expanding-window Year-2 seasonal folds (Q1_Winter..Q4_Autumn)."""
    splits: list[SplitSpec] = []
    for fold in SEASONAL_FOLDS:
        test_start_dt = parse_utc_timestamp(fold["start_utc"])
        val_start_dt = test_start_dt - timedelta(days=SEASONAL_VAL_DAYS)
        splits.append(
            SplitSpec(
                name=fold["name"],
                train_start_utc=WARMUP_END_UTC,
                val_start_utc=format_api_utc(val_start_dt),
                val_end_utc=fold["start_utc"],
                test_start_utc=fold["start_utc"],
                test_end_utc=fold["end_utc"],
            )
        )
    return splits


def get_all_split_specs() -> list[SplitSpec]:
    """Return the primary Year-1 split followed by all 4 Year-2 seasonal folds."""
    return [get_primary_year1_split(), *get_seasonal_expanding_splits()]


def slice_purged_split(
    df: pd.DataFrame,
    split: SplitSpec,
    horizon_hours: int,
    *,
    drop_na_targets: bool = True,
) -> dict[str, pd.DataFrame]:
    """Slice df into horizon-purged Train / Val / Test DataFrames for a given split."""
    if horizon_hours not in HORIZON_STEPS:
        raise ValueError(
            f"Unsupported horizon_hours={horizon_hours}; expected one of {HORIZONS_HOURS}"
        )

    target_col = f"target_{horizon_hours}h"
    target_ts_col = f"target_ts_{horizon_hours}h"
    ts = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    target_ts = pd.to_datetime(df[target_ts_col], utc=True)

    train_start = pd.Timestamp(parse_utc_timestamp(split.train_start_utc))
    val_start = pd.Timestamp(parse_utc_timestamp(split.val_start_utc))
    val_end = pd.Timestamp(parse_utc_timestamp(split.val_end_utc))

    train_mask = (ts >= train_start) & (ts < val_start) & (target_ts < val_start)
    val_mask = (ts >= val_start) & (ts < val_end) & (target_ts < val_end)

    train_df = df.loc[train_mask].copy()
    val_df = df.loc[val_mask].copy()

    if split.test_start_utc is not None and split.test_end_utc is not None:
        test_start = pd.Timestamp(parse_utc_timestamp(split.test_start_utc))
        test_end = pd.Timestamp(parse_utc_timestamp(split.test_end_utc))
        test_mask = (ts >= test_start) & (ts < test_end)
        test_df = df.loc[test_mask].copy()
    else:
        test_df = df.iloc[0:0].copy()

    if drop_na_targets:
        train_df = train_df[train_df[target_col].notna()].copy()
        val_df = val_df[val_df[target_col].notna()].copy()
        test_df = test_df[test_df[target_col].notna()].copy()

    return {"train": train_df, "val": val_df, "test": test_df}


def _summarize_partition(part_df: pd.DataFrame, horizon_hours: int) -> dict[str, Any]:
    """Summarize row count and min/max timestamps for a split partition."""
    if part_df.empty:
        return {
            "row_count": 0,
            "min_ts_utc": None,
            "max_ts_utc": None,
            "min_target_ts_utc": None,
            "max_target_ts_utc": None,
        }
    target_ts_col = f"target_ts_{horizon_hours}h"
    return {
        "row_count": int(len(part_df)),
        "min_ts_utc": part_df[TIMESTAMP_COL].min().strftime("%Y-%m-%dT%H:%MZ"),
        "max_ts_utc": part_df[TIMESTAMP_COL].max().strftime("%Y-%m-%dT%H:%MZ"),
        "min_target_ts_utc": part_df[target_ts_col].min().strftime("%Y-%m-%dT%H:%MZ"),
        "max_target_ts_utc": part_df[target_ts_col].max().strftime("%Y-%m-%dT%H:%MZ"),
    }


def build_split_manifest(features_df: pd.DataFrame) -> dict[str, Any]:
    """Build a complete manifest of feature groups and purged split boundaries."""
    excluded_non_feature = [
        TIMESTAMP_COL,
        "timestamp_to_utc",
        ACTUAL_COL,
        OFFICIAL_FORECAST_REF_COL,
        *[f"target_{h}h" for h in HORIZONS_HOURS],
        *[f"target_ts_{h}h" for h in HORIZONS_HOURS],
    ]

    splits_summary: dict[str, Any] = {}
    for split in get_all_split_specs():
        per_horizon: dict[str, Any] = {}
        for horizon_h in HORIZONS_HOURS:
            sliced = slice_purged_split(
                features_df, split, horizon_h, drop_na_targets=True
            )
            per_horizon[f"{horizon_h}h"] = {
                "train": _summarize_partition(sliced["train"], horizon_h),
                "val": _summarize_partition(sliced["val"], horizon_h),
                "test": _summarize_partition(sliced["test"], horizon_h),
            }
        splits_summary[split.name] = {
            "train_start_utc": split.train_start_utc,
            "val_start_utc": split.val_start_utc,
            "val_end_utc": split.val_end_utc,
            "test_start_utc": split.test_start_utc,
            "test_end_utc": split.test_end_utc,
            "horizons": per_horizon,
        }

    return {
        "total_rows": int(len(features_df)),
        "feature_count": len(ALL_FEATURE_COLUMNS),
        "feature_groups": {k: list(v) for k, v in FEATURE_GROUPS.items()},
        "all_feature_columns": list(ALL_FEATURE_COLUMNS),
        "excluded_non_feature_columns": excluded_non_feature,
        "warmup_steps": WARMUP_STEPS,
        "warmup_end_utc": WARMUP_END_UTC,
        "horizons_hours": list(HORIZONS_HOURS),
        "splits": splits_summary,
    }


def save_phase2_artifacts(
    features_df: pd.DataFrame,
    split_manifest: dict[str, Any],
    *,
    features_path: Path = FEATURES_PARQUET_PATH,
    manifest_path: Path = SPLIT_MANIFEST_PATH,
) -> None:
    """Persist Phase 2 feature/target Parquet and purged split manifest JSON."""
    features_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(features_path, index=False)
    manifest_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
