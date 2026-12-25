"""Uniform 30-minute UTC preprocessing, gap auditing, and causal missing-data handling."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research_core.config import (
    ACTUAL_COL,
    ALLOWED_API_BASE_URL,
    CAUSAL_INPUT_COL,
    DATA_END_UTC,
    DATA_START_UTC,
    FETCH_MANIFEST_PATH,
    GAP_AUDIT_PATH,
    INTERVAL_MINUTES,
    MAX_CAUSAL_FFILL_STEPS,
    OFFICIAL_FORECAST_REF_COL,
    PROCESSED_PARQUET_PATH,
    TIMESTAMP_COL,
)
from research_core.data.fetch_carbon import parse_utc_timestamp


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file via bounded chunked streaming."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(65536)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def audit_gaps(
    df: pd.DataFrame,
    *,
    raw_null_actual_count: int,
    missing_timestamp_count: int,
    interval_minutes: int = INTERVAL_MINUTES,
) -> dict[str, Any]:
    """Generate an exact gap audit report on the uniform 30-minute UTC grid."""
    total_slots = int(len(df))
    actual_missing_mask = df[ACTUAL_COL].isna().to_numpy(dtype=bool)
    missing_actual_count = int(actual_missing_mask.sum())
    observed_actual_count = total_slots - missing_actual_count
    missing_actual_pct = (
        round((missing_actual_count / total_slots) * 100.0, 6)
        if total_slots > 0
        else 0.0
    )

    missing_forecast_count = int(df[OFFICIAL_FORECAST_REF_COL].isna().sum())
    missing_forecast_pct = (
        round((missing_forecast_count / total_slots) * 100.0, 6)
        if total_slots > 0
        else 0.0
    )

    timestamps = df[TIMESTAMP_COL].to_list()
    gap_runs: list[dict[str, Any]] = []
    idx = 0
    while idx < total_slots:
        if not actual_missing_mask[idx]:
            idx += 1
            continue
        run_start = idx
        while idx < total_slots and actual_missing_mask[idx]:
            idx += 1
        run_end = idx - 1
        length_slots = run_end - run_start + 1
        gap_runs.append(
            {
                "start_utc": timestamps[run_start].strftime("%Y-%m-%dT%H:%MZ"),
                "end_utc": timestamps[run_end].strftime("%Y-%m-%dT%H:%MZ"),
                "length_slots": int(length_slots),
                "length_hours": round(length_slots * (interval_minutes / 60.0), 2),
            }
        )

    lengths = [run["length_slots"] for run in gap_runs]
    histogram = {
        "1": sum(1 for n in lengths if n == 1),
        "2": sum(1 for n in lengths if n == 2),
        "3_to_6": sum(1 for n in lengths if 3 <= n <= 6),
        "gt_6": sum(1 for n in lengths if n > 6),
    }

    longest_gaps = sorted(
        gap_runs,
        key=lambda item: (-item["length_slots"], item["start_utc"]),
    )[:10]

    window_start_utc = (
        timestamps[0].strftime("%Y-%m-%dT%H:%MZ") if timestamps else ""
    )
    window_end_utc = (
        (timestamps[-1] + pd.Timedelta(minutes=interval_minutes)).strftime(
            "%Y-%m-%dT%H:%MZ"
        )
        if timestamps
        else ""
    )

    return {
        "window_start_utc": window_start_utc,
        "window_end_utc": window_end_utc,
        "interval_minutes": interval_minutes,
        "total_expected_slots": total_slots,
        "observed_actual_count": observed_actual_count,
        "missing_actual_count": missing_actual_count,
        "missing_actual_pct": missing_actual_pct,
        "raw_null_actual_count": int(raw_null_actual_count),
        "missing_timestamp_count": int(missing_timestamp_count),
        "missing_official_forecast_count": missing_forecast_count,
        "missing_official_forecast_pct": missing_forecast_pct,
        "gap_count": len(gap_runs),
        "max_gap_slots": max(lengths) if lengths else 0,
        "max_gap_hours": (
            round(max(lengths) * (interval_minutes / 60.0), 2) if lengths else 0.0
        ),
        "mean_gap_slots": round(float(np.mean(lengths)), 4) if lengths else 0.0,
        "gap_length_histogram": histogram,
        "longest_gaps": longest_gaps,
    }


def _compute_steps_since_last_actual(is_missing: np.ndarray) -> np.ndarray:
    """Compute strictly causal steps elapsed since the last observed actual."""
    steps = np.full(len(is_missing), np.nan, dtype=np.float64)
    seen_observation = False
    counter = 0
    for idx, missing in enumerate(is_missing):
        if not missing:
            seen_observation = True
            counter = 0
            steps[idx] = 0.0
        elif seen_observation:
            counter += 1
            steps[idx] = float(counter)
    return steps


def preprocess_carbon_data(
    raw_df: pd.DataFrame,
    *,
    start_utc: str = DATA_START_UTC,
    end_utc: str = DATA_END_UTC,
    max_causal_ffill_steps: int = MAX_CAUSAL_FFILL_STEPS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reindex onto a uniform 30-min UTC grid and apply strictly causal gap handling."""
    if max_causal_ffill_steps < 0:
        raise ValueError("max_causal_ffill_steps must be non-negative")

    start_dt = pd.Timestamp(parse_utc_timestamp(start_utc))
    end_dt = pd.Timestamp(parse_utc_timestamp(end_utc))
    uniform_index = pd.date_range(
        start=start_dt,
        end=end_dt,
        freq=f"{INTERVAL_MINUTES}min",
        inclusive="left",
        tz="UTC",
    )

    working = raw_df.copy()
    if not working.empty:
        working[TIMESTAMP_COL] = pd.to_datetime(working[TIMESTAMP_COL], utc=True)
        working = working[
            (working[TIMESTAMP_COL] >= start_dt) & (working[TIMESTAMP_COL] < end_dt)
        ].copy()
        working[ACTUAL_COL] = pd.to_numeric(
            working[ACTUAL_COL], errors="coerce"
        ).astype("float64")
        working[OFFICIAL_FORECAST_REF_COL] = pd.to_numeric(
            working[OFFICIAL_FORECAST_REF_COL], errors="coerce"
        ).astype("float64")
        working["_has_actual"] = working[ACTUAL_COL].notna().astype("int8")
        working = (
            working.sort_values(
                [TIMESTAMP_COL, "_has_actual"], ascending=[True, False]
            )
            .drop_duplicates(subset=[TIMESTAMP_COL], keep="first")
            .drop(columns=["_has_actual"])
        )
        dedup_in_grid = working[working[TIMESTAMP_COL].isin(uniform_index)]
        raw_null_actual_count = int(dedup_in_grid[ACTUAL_COL].isna().sum())
        missing_timestamp_count = int(len(uniform_index) - len(dedup_in_grid))
        indexed = working.set_index(TIMESTAMP_COL)
    else:
        raw_null_actual_count = 0
        missing_timestamp_count = int(len(uniform_index))
        indexed = pd.DataFrame(
            columns=[ACTUAL_COL, OFFICIAL_FORECAST_REF_COL, "intensity_index"],
            index=pd.DatetimeIndex([], tz="UTC", name=TIMESTAMP_COL),
        )

    aligned = indexed.reindex(uniform_index)
    aligned.index.name = TIMESTAMP_COL
    df = aligned.reset_index()

    if "timestamp_to_utc" not in df.columns:
        df["timestamp_to_utc"] = df[TIMESTAMP_COL] + pd.Timedelta(
            minutes=INTERVAL_MINUTES
        )
    else:
        df["timestamp_to_utc"] = df[TIMESTAMP_COL] + pd.Timedelta(
            minutes=INTERVAL_MINUTES
        )

    # Ensure strictly typed ground-truth and exogenous reference columns (no fallback!)
    df[ACTUAL_COL] = pd.to_numeric(df[ACTUAL_COL], errors="coerce").astype("float64")
    df[OFFICIAL_FORECAST_REF_COL] = pd.to_numeric(
        df[OFFICIAL_FORECAST_REF_COL], errors="coerce"
    ).astype("float64")

    # Strictly causal bounded forward-fill on feature input column ONLY (never bfill).
    if max_causal_ffill_steps > 0:
        df[CAUSAL_INPUT_COL] = df[ACTUAL_COL].ffill(limit=max_causal_ffill_steps)
    else:
        df[CAUSAL_INPUT_COL] = df[ACTUAL_COL].copy()

    actual_missing_mask = df[ACTUAL_COL].isna().to_numpy(dtype=bool)
    df["is_actual_missing"] = actual_missing_mask.astype("int8")
    df["is_causal_imputed"] = (
        df[ACTUAL_COL].isna() & df[CAUSAL_INPUT_COL].notna()
    ).astype("int8")
    df["steps_since_last_actual"] = _compute_steps_since_last_actual(
        actual_missing_mask
    )

    ordered_cols = [
        TIMESTAMP_COL,
        "timestamp_to_utc",
        ACTUAL_COL,
        CAUSAL_INPUT_COL,
        OFFICIAL_FORECAST_REF_COL,
        "intensity_index",
        "is_actual_missing",
        "is_causal_imputed",
        "steps_since_last_actual",
    ]
    df = df[ordered_cols]

    gap_audit = audit_gaps(
        df,
        raw_null_actual_count=raw_null_actual_count,
        missing_timestamp_count=missing_timestamp_count,
    )
    return df, gap_audit


def save_phase1_artifacts(
    processed_df: pd.DataFrame,
    gap_audit: dict[str, Any],
    fetch_stats: dict[str, Any],
    *,
    processed_path: Path = PROCESSED_PARQUET_PATH,
    gap_audit_path: Path = GAP_AUDIT_PATH,
    manifest_path: Path = FETCH_MANIFEST_PATH,
) -> dict[str, Any]:
    """Persist processed Parquet, gap audit JSON, and SHA-256 fetch manifest."""
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    gap_audit_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    processed_df.to_parquet(processed_path, index=False)
    gap_audit_path.write_text(json.dumps(gap_audit, indent=2), encoding="utf-8")

    sha256_hex = compute_file_sha256(processed_path)
    manifest: dict[str, Any] = {
        "window_start_utc": fetch_stats["window_start_utc"],
        "window_end_utc": fetch_stats["window_end_utc"],
        "chunk_days": fetch_stats["chunk_days"],
        "chunk_count": fetch_stats["chunk_count"],
        "chunks_fetched_from_network": fetch_stats.get(
            "chunks_fetched_from_network", 0
        ),
        "chunks_loaded_from_cache": fetch_stats.get("chunks_loaded_from_cache", 0),
        "raw_row_count": fetch_stats["raw_row_count"],
        "processed_row_count": int(len(processed_df)),
        "processed_parquet_path": processed_path.name,
        "processed_parquet_sha256": sha256_hex,
        "source_url_base": ALLOWED_API_BASE_URL,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
