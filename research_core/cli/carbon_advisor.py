"""Developer CLI utility for carbon-aware batch workload scheduling."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

from research_core.config import (
    ACTUAL_COL,
    ALLOWED_API_BASE_URL,
    HORIZONS_HOURS,
    MODELS_DIR,
    PROCESSED_PARQUET_PATH,
    SEASONAL_FOLDS,
    TIMESTAMP_COL,
    WORKLOAD_PRESETS,
)
from research_core.data.fetch_carbon import (
    format_api_utc,
    parse_api_records,
    parse_utc_timestamp,
)
from research_core.data.fetch_carbon import fetch_json_bounded
from research_core.data.preprocess import preprocess_carbon_data
from research_core.features.causal_features import (
    ALL_FEATURE_COLUMNS,
    build_causal_features_and_targets,
)
from research_core.simulation.scheduler import (
    build_piecewise_linear_trajectory,
    select_optimal_slot,
    validate_duration_and_slack_hours,
)


def validate_schedule_inputs(
    duration_hours: Any,
    slack_hours: Any,
    power_watts: Any,
) -> tuple[int, int, float]:
    """Validate CLI and helper scheduling inputs (duration 1-12h, slack 0-24h, power > 0)."""
    dur, slk = validate_duration_and_slack_hours(duration_hours, slack_hours)
    if isinstance(power_watts, bool):
        raise ValueError("power_watts must be a finite positive number, got bool")
    if not isinstance(power_watts, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"power_watts must be a finite positive number, got {type(power_watts).__name__}"
        )
    pwr = float(power_watts)
    if not math.isfinite(pwr) or pwr <= 0.0:
        raise ValueError(
            f"power_watts must be a finite positive number, got {power_watts!r}"
        )
    return dur, slk, pwr


def select_causal_model_fold(ref_ts: pd.Timestamp) -> str:
    """Map a UTC reference timestamp to its corresponding LightGBM seasonal fold."""
    ts = ref_ts.tz_convert("UTC") if ref_ts.tzinfo is not None else ref_ts.tz_localize("UTC")
    for fold in SEASONAL_FOLDS:
        start_dt = pd.Timestamp(parse_utc_timestamp(fold["start_utc"]))
        end_dt = pd.Timestamp(parse_utc_timestamp(fold["end_utc"]))
        if start_dt <= ts < end_dt:
            return fold["name"]
    return "Q4_Autumn"


def predict_anchors_with_txt_models(
    feature_row: pd.DataFrame,
    fold_name: str,
    *,
    models_dir: Path | None = None,
) -> list[float]:
    """Predict [actual_t0, 1h, 3h, 6h, 12h, 24h] intensity anchors using native .txt boosters."""
    if len(feature_row) != 1:
        raise ValueError(f"Expected a 1-row feature DataFrame, got {len(feature_row)}")
    actual_t0 = float(feature_row[ACTUAL_COL].iloc[0])
    if not np.isfinite(actual_t0):
        raise ValueError("Reference timestamp must have a finite actual_gco2_kwh value")

    resolved_models_dir = MODELS_DIR if models_dir is None else models_dir
    x_row = np.ascontiguousarray(
        feature_row[list(ALL_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    )
    anchors = [actual_t0]
    for horizon_h in HORIZONS_HOURS:
        model_path = resolved_models_dir / f"lgbm_{fold_name}_h{horizon_h}h.txt"
        if not model_path.exists():
            raise FileNotFoundError(
                f"LightGBM native model not found at '{model_path}'. Run --phase 3 first."
            )
        booster = lgb.Booster(model_file=str(model_path))
        pred_val = float(booster.predict(x_row)[0])
        anchors.append(max(0.0, pred_val))
    return anchors


def build_scheduling_snippets(start_dt: datetime, preset_name: str) -> dict[str, str]:
    """Generate copy-pasteable scheduling snippets (never executed)."""
    utc_dt = start_dt.astimezone(timezone.utc)
    cron_expr = f"{utc_dt.minute} {utc_dt.hour} {utc_dt.day} {utc_dt.month} *"
    task_name = f"carbon-advisor-{preset_name}"
    win_time = utc_dt.strftime("%H:%M")
    win_date = utc_dt.strftime("%m/%d/%Y")

    return {
        "linux_cron": f"{cron_expr} /path/to/your_workload.sh  # UTC",
        "windows_task_scheduler": (
            f'schtasks /Create /SC ONCE /TN "{task_name}" '
            f'/TR "your_workload.bat" /ST {win_time} /SD {win_date}'
        ),
        "github_actions_yaml": (
            "on:\n"
            "  schedule:\n"
            f"    - cron: '{cron_expr}'  # UTC"
        ),
    }


def _compute_recommendation_from_history(
    history_df: pd.DataFrame,
    *,
    ref_idx: int,
    duration_hours: int,
    slack_hours: int,
    power_watts: float,
    preset_name: str,
    mode: str,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Build causal features from history_df and optimize start slot for ref_idx."""
    duration_hours, slack_hours, power_watts = validate_schedule_inputs(
        duration_hours, slack_hours, power_watts
    )
    resolved_models_dir = MODELS_DIR if models_dir is None else models_dir
    features_df = build_causal_features_and_targets(history_df)
    ref_row = features_df.iloc[[ref_idx]]
    ref_ts = pd.Timestamp(ref_row[TIMESTAMP_COL].iloc[0])
    fold_name = select_causal_model_fold(ref_ts)

    anchors = predict_anchors_with_txt_models(
        ref_row, fold_name, models_dir=resolved_models_dir
    )
    duration_slots = duration_hours * 2
    slack_slots = slack_hours * 2
    total_steps = slack_slots + duration_slots

    trajectory = build_piecewise_linear_trajectory(
        np.asarray(anchors, dtype=np.float64), total_steps
    )
    best_slot = select_optimal_slot(trajectory, duration_slots, slack_slots)

    immediate_mean = float(np.mean(trajectory[:duration_slots]))
    recommended_mean = float(
        np.mean(trajectory[best_slot : best_slot + duration_slots])
    )
    delay_hours = best_slot * 0.5
    energy_kwh = (power_watts / 1000.0) * float(duration_hours)
    immediate_co2_grams = immediate_mean * energy_kwh
    recommended_co2_grams = recommended_mean * energy_kwh
    co2_saved_grams = max(0.0, immediate_co2_grams - recommended_co2_grams)
    co2_reduction_pct = (
        100.0 * (immediate_mean - recommended_mean) / immediate_mean
        if immediate_mean > 0.0
        else 0.0
    )

    arrival_dt = ref_ts.to_pydatetime().astimezone(timezone.utc)
    rec_start_dt = arrival_dt + timedelta(hours=delay_hours)
    rec_end_dt = rec_start_dt + timedelta(hours=duration_hours)

    return {
        "mode": mode,
        "preset": preset_name,
        "model_fold": fold_name,
        "arrival_utc": arrival_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "recommended_start_utc": rec_start_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "recommended_end_utc": rec_end_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "delay_hours": round(delay_hours, 2),
        "duration_hours": duration_hours,
        "slack_hours": slack_hours,
        "power_watts": round(power_watts, 2),
        "energy_kwh": round(energy_kwh, 4),
        "anchors_gco2_kwh": {
            label: round(val, 2)
            for label, val in zip(("0h", "1h", "3h", "6h", "12h", "24h"), anchors)
        },
        "immediate_expected_gco2_kwh": round(immediate_mean, 2),
        "recommended_expected_gco2_kwh": round(recommended_mean, 2),
        "immediate_expected_co2_grams": round(immediate_co2_grams, 2),
        "recommended_expected_co2_grams": round(recommended_co2_grams, 2),
        "estimated_co2_saved_grams": round(co2_saved_grams, 2),
        "estimated_co2_reduction_pct": round(co2_reduction_pct, 2),
        "snippets": build_scheduling_snippets(rec_start_dt, preset_name),
    }


def recommend_schedule_offline(
    *,
    duration_hours: int,
    slack_hours: int,
    power_watts: float,
    preset_name: str = "custom",
    at_utc: str | None = None,
    processed_path: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Recommend lowest-carbon start window strictly from local cached data + .txt models."""
    duration_hours, slack_hours, power_watts = validate_schedule_inputs(
        duration_hours, slack_hours, power_watts
    )
    resolved_processed_path = (
        PROCESSED_PARQUET_PATH if processed_path is None else processed_path
    )
    resolved_models_dir = MODELS_DIR if models_dir is None else models_dir
    if not resolved_processed_path.exists():
        raise FileNotFoundError(
            f"Processed Parquet not found at '{resolved_processed_path}'. Run --phase 1 first."
        )

    df = pd.read_parquet(resolved_processed_path)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

    if at_utc is not None:
        cutoff = pd.Timestamp(parse_utc_timestamp(at_utc))
        df = df[df[TIMESTAMP_COL] <= cutoff].reset_index(drop=True)

    valid_actual_idx = df.index[df[ACTUAL_COL].notna()].to_numpy()
    if len(valid_actual_idx) == 0:
        raise ValueError("No observed actual_gco2_kwh rows found prior to reference timestamp")

    end_pos = int(valid_actual_idx[-1])
    start_pos = max(0, end_pos - 400)
    history_slice = df.iloc[start_pos : end_pos + 1].reset_index(drop=True)

    return _compute_recommendation_from_history(
        history_slice,
        ref_idx=len(history_slice) - 1,
        duration_hours=duration_hours,
        slack_hours=slack_hours,
        power_watts=power_watts,
        preset_name=preset_name,
        mode="offline",
        models_dir=resolved_models_dir,
    )


def recommend_schedule_live(
    *,
    duration_hours: int,
    slack_hours: int,
    power_watts: float,
    preset_name: str = "custom",
    now_utc: datetime | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Fetch trailing 8 days via allowlisted UK Carbon Intensity API and schedule causally."""
    duration_hours, slack_hours, power_watts = validate_schedule_inputs(
        duration_hours, slack_hours, power_watts
    )
    resolved_models_dir = MODELS_DIR if models_dir is None else models_dir
    ref_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    floored_min = 30 if ref_now.minute >= 30 else 0
    grid_now = ref_now.replace(minute=floored_min, second=0, microsecond=0)
    window_end_dt = grid_now + timedelta(minutes=30)
    window_start_dt = window_end_dt - timedelta(days=8)

    s_api = format_api_utc(window_start_dt)
    e_api = format_api_utc(window_end_dt)
    url = f"{ALLOWED_API_BASE_URL}intensity/{s_api}/{e_api}"

    with requests.Session() as session:
        payload = fetch_json_bounded(session, url)

    raw_df = parse_api_records(payload)
    processed_df, _ = preprocess_carbon_data(
        raw_df, start_utc=s_api, end_utc=e_api
    )

    valid_actual_idx = processed_df.index[processed_df[ACTUAL_COL].notna()].to_numpy()
    if len(valid_actual_idx) == 0:
        raise RuntimeError(
            "Live API response contained no observed intensity.actual values in trailing 8 days"
        )
    ref_idx = int(valid_actual_idx[-1])
    history_slice = processed_df.iloc[: ref_idx + 1].reset_index(drop=True)

    return _compute_recommendation_from_history(
        history_slice,
        ref_idx=len(history_slice) - 1,
        duration_hours=duration_hours,
        slack_hours=slack_hours,
        power_watts=power_watts,
        preset_name=preset_name,
        mode="live",
        models_dir=resolved_models_dir,
    )


def format_human_report(rec: dict[str, Any]) -> str:
    """Format recommendation dictionary into a concise developer terminal report."""
    lines = [
        f"Carbon-Advisor Recommendation ({rec['mode'].upper()} | preset={rec['preset']} | model={rec['model_fold']})",
        f"  Arrival UTC:         {rec['arrival_utc']}",
        f"  Recommended Start:   {rec['recommended_start_utc']} (delay +{rec['delay_hours']:.1f}h)",
        f"  Recommended End:     {rec['recommended_end_utc']} (duration {rec['duration_hours']}h, SLA <= {rec['slack_hours']}h)",
        f"  Expected Intensity:  {rec['recommended_expected_gco2_kwh']:.2f} vs {rec['immediate_expected_gco2_kwh']:.2f} gCO2/kWh (immediate)",
        f"  Estimated Savings:   {rec['estimated_co2_saved_grams']:.2f} gCO2 ({rec['estimated_co2_reduction_pct']:.2f}%) at {rec['power_watts']:.0f}W ({rec['energy_kwh']:.3f} kWh)",
        "  Snippets:",
        f"    [cron]     {rec['snippets']['linux_cron']}",
        f"    [schtasks] {rec['snippets']['windows_task_scheduler']}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for carbon-advisor."""
    parser = argparse.ArgumentParser(
        description="Carbon-aware workload scheduling advisor using causal LightGBM .txt models."
    )
    parser.add_argument(
        "--preset",
        choices=[*WORKLOAD_PRESETS.keys(), "custom"],
        default="ml-training",
        help="Workload preset defaults (duration, slack, power-watts).",
    )
    parser.add_argument("--duration", type=int, default=None, help="Job duration in hours (1-12).")
    parser.add_argument(
        "--slack",
        type=int,
        default=None,
        help="SLA start slack window in hours (0-24; 0 means run immediately).",
    )
    parser.add_argument("--power-watts", type=float, default=None, help="Average workload power draw in Watts.")
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="offline (zero network, local cache) or live (allowlisted UK grid API).",
    )
    parser.add_argument(
        "--at",
        type=str,
        default=None,
        help="Optional UTC reference timestamp YYYY-MM-DDTHH:MMZ for offline mode.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output instead of text report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for carbon-advisor."""
    parser = build_parser()
    args = parser.parse_args(argv)

    preset_cfg = WORKLOAD_PRESETS.get(
        args.preset,
        {"duration_hours": 2, "slack_hours": 12, "power_watts": 250.0},
    )
    raw_duration = args.duration if args.duration is not None else preset_cfg["duration_hours"]
    raw_slack = args.slack if args.slack is not None else preset_cfg["slack_hours"]
    raw_power = args.power_watts if args.power_watts is not None else preset_cfg["power_watts"]
    duration_h, slack_h, power_w = validate_schedule_inputs(
        raw_duration, raw_slack, raw_power
    )

    if args.mode == "offline":
        rec = recommend_schedule_offline(
            duration_hours=duration_h,
            slack_hours=slack_h,
            power_watts=power_w,
            preset_name=args.preset,
            at_utc=args.at,
        )
    else:
        rec = recommend_schedule_live(
            duration_hours=duration_h,
            slack_hours=slack_h,
            power_watts=power_w,
            preset_name=args.preset,
        )

    if args.json:
        print(json.dumps(rec, indent=2, allow_nan=False))
    else:
        print(format_human_report(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
