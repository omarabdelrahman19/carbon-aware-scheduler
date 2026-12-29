"""Causal batch workload scheduling simulator, tail regret, and Phase 4 exports."""

import math
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from research_core.config import (
    ACTUAL_COL,
    BOOTSTRAP_BLOCK_SIZE,
    BOOTSTRAP_CONFIDENCE_LEVEL,
    BOOTSTRAP_SAMPLES,
    DASHBOARD_ARTIFACTS_DIR,
    INTERVAL_MINUTES,
    PAPER_ARTIFACTS_DIR,
    RANDOM_SEED,
    SEASONAL_FOLDS,
    SIM_DURATIONS_HOURS,
    SIM_SLACK_HOURS,
    TIMESTAMP_COL,
    WORKLOAD_PRESETS,
)
from research_core.schemas import validate_simulation_artifact, write_validated_json

ANCHOR_HOURS: Final[tuple[int, ...]] = (0, 1, 3, 6, 12, 24)
ANCHOR_STEPS: Final[tuple[int, ...]] = tuple(h * 2 for h in ANCHOR_HOURS)
MIN_DURATION_HOURS: Final[int] = 1
MAX_DURATION_HOURS: Final[int] = 12
MIN_SLACK_HOURS: Final[int] = 0
MAX_SLACK_HOURS: Final[int] = 24
MIN_DURATION_SLOTS: Final[int] = MIN_DURATION_HOURS * 2
MAX_DURATION_SLOTS: Final[int] = MAX_DURATION_HOURS * 2
MIN_SLACK_SLOTS: Final[int] = MIN_SLACK_HOURS * 2
MAX_SLACK_SLOTS: Final[int] = MAX_SLACK_HOURS * 2
POLICIES: Final[tuple[str, ...]] = (
    "immediate",
    "baseline_forecast",
    "lightgbm_forecast",
    "oracle",
)

POLICY_NOTES: Final[dict[str, str]] = {
    "immediate": "Baseline zero-delay policy starting unconditionally at job arrival t_0.",
    "baseline_forecast": (
        "Strictly causal baseline using 24h seasonal naive anchors [y(t_0), 1h..24h] "
        "emitted at t_0 (piecewise-linearly interpolated, flat-clamped past 24h)."
    ),
    "lightgbm_forecast": (
        "Strictly causal ML policy using multi-horizon LightGBM anchors [y(t_0), 1h..24h] "
        "emitted at t_0 (piecewise-linearly interpolated, flat-clamped past 24h)."
    ),
    "oracle": (
        "Theoretical upper-bound policy with hindsight access to future ground truth actuals."
    ),
}


def build_interpolation_matrix(total_steps: int) -> np.ndarray:
    """Build (6, total_steps) linear interpolation weight matrix for anchors (0, 2, 6, 12, 24, 48)."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    weights = np.zeros((len(ANCHOR_STEPS), total_steps), dtype=np.float64)
    x_grid = np.arange(total_steps, dtype=np.float64)
    for idx in range(len(ANCHOR_STEPS)):
        unit = np.zeros(len(ANCHOR_STEPS), dtype=np.float64)
        unit[idx] = 1.0
        weights[idx, :] = np.interp(x_grid, ANCHOR_STEPS, unit)
    return weights


def build_piecewise_linear_trajectory(
    anchors: np.ndarray, total_steps: int
) -> np.ndarray:
    """Piecewise-linearly interpolate 6 anchor forecasts across total_steps, flat-clamped past 24h."""
    arr = np.asarray(anchors, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != len(ANCHOR_STEPS):
            raise ValueError(f"Expected 6 anchors, got shape {arr.shape}")
        x_grid = np.arange(total_steps, dtype=np.float64)
        return np.interp(x_grid, ANCHOR_STEPS, arr)
    if arr.ndim == 2:
        if arr.shape[1] != len(ANCHOR_STEPS):
            raise ValueError(f"Expected shape (N, 6), got {arr.shape}")
        weights = build_interpolation_matrix(total_steps)
        return arr @ weights
    raise ValueError(f"anchors must be 1D or 2D, got shape {arr.shape}")


def _validate_bounded_int(
    value: Any, name: str, min_val: int, max_val: int
) -> int:
    """Validate that value is a non-boolean finite integer within [min_val, max_val]."""
    if isinstance(value, bool):
        raise ValueError(
            f"{name} must be an integer between {min_val} and {max_val}, got bool"
        )
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ValueError(
                f"{name} must be a finite integer between {min_val} and {max_val}, got {value!r}"
            )
        raise ValueError(
            f"{name} must be an integer between {min_val} and {max_val}, got float {value!r}"
        )
    if not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{name} must be an integer between {min_val} and {max_val}, got {type(value).__name__}"
        )
    int_val = int(value)
    if int_val < min_val or int_val > max_val:
        raise ValueError(
            f"{name} must be between {min_val} and {max_val}, got {int_val}"
        )
    return int_val


def validate_duration_and_slack_hours(
    duration_hours: Any, slack_hours: Any
) -> tuple[int, int]:
    """Validate scheduling duration (1-12h) and SLA slack (0-24h)."""
    dur = _validate_bounded_int(
        duration_hours, "duration_hours", MIN_DURATION_HOURS, MAX_DURATION_HOURS
    )
    slk = _validate_bounded_int(
        slack_hours, "slack_hours", MIN_SLACK_HOURS, MAX_SLACK_HOURS
    )
    return dur, slk


def select_optimal_slot(
    trajectory: np.ndarray, duration_slots: int, slack_slots: int
) -> int:
    """Select earliest delay offset delta in [0, slack_slots] minimizing duration-window mean."""
    duration_slots = _validate_bounded_int(
        duration_slots, "duration_slots", MIN_DURATION_SLOTS, MAX_DURATION_SLOTS
    )
    slack_slots = _validate_bounded_int(
        slack_slots, "slack_slots", MIN_SLACK_SLOTS, MAX_SLACK_SLOTS
    )
    traj = np.asarray(trajectory, dtype=np.float64)
    required = slack_slots + duration_slots
    if traj.ndim != 1 or len(traj) < required:
        raise ValueError(
            f"Expected 1D trajectory of length >= {required}, got shape {traj.shape}"
        )
    if not np.all(np.isfinite(traj[:required])):
        raise ValueError(
            "trajectory must contain only finite values within the candidate window"
        )
    csum = np.concatenate(([0.0], np.cumsum(traj[:required])))
    window_means = (csum[duration_slots:] - csum[:-duration_slots]) / float(
        duration_slots
    )
    return int(np.argmin(window_means))


def _select_optimal_slots_batch(
    trajectories: np.ndarray, duration_slots: int, slack_slots: int
) -> np.ndarray:
    """Vectorized earliest-argmin slot selection across N arrival trajectories."""
    required = slack_slots + duration_slots
    n_jobs = trajectories.shape[0]
    csum = np.concatenate(
        [np.zeros((n_jobs, 1), dtype=np.float64), np.cumsum(trajectories[:, :required], axis=1)],
        axis=1,
    )
    window_sums = csum[:, duration_slots:] - csum[:, :-duration_slots]
    return np.argmin(window_sums, axis=1).astype(np.int64)


def _extract_evaluable_arrivals(
    test_predictions_df: pd.DataFrame,
    duration_hours: int,
    slack_hours: int,
) -> dict[str, Any]:
    """Extract evaluable arrivals and causal t_0 anchor matrices without future leakage."""
    duration_hours, slack_hours = validate_duration_and_slack_hours(
        duration_hours, slack_hours
    )
    duration_slots = duration_hours * 2
    slack_slots = slack_hours * 2
    total_steps = slack_slots + duration_slots

    df = test_predictions_df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    actual_series = pd.to_numeric(df[ACTUAL_COL], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if len(actual_series) < total_steps:
        raise ValueError(
            f"Need at least {total_steps} rows to simulate D={duration_hours}h, S={slack_hours}h"
        )

    actual_windows = np.lib.stride_tricks.sliding_window_view(
        actual_series, total_steps
    )
    n_candidates = actual_windows.shape[0]

    lgbm_cols = [ACTUAL_COL, "lgbm_1h", "lgbm_3h", "lgbm_6h", "lgbm_12h", "lgbm_24h"]
    base_cols = [
        ACTUAL_COL,
        "seasonal_naive_24h_1h",
        "seasonal_naive_24h_3h",
        "seasonal_naive_24h_6h",
        "seasonal_naive_24h_12h",
        "seasonal_naive_24h_24h",
    ]
    lgbm_anchors_all = df[lgbm_cols].to_numpy(dtype=np.float64)[:n_candidates]
    base_anchors_all = df[base_cols].to_numpy(dtype=np.float64)[:n_candidates]

    valid_mask = (
        np.all(np.isfinite(actual_windows), axis=1)
        & np.all(np.isfinite(lgbm_anchors_all), axis=1)
        & np.all(np.isfinite(base_anchors_all), axis=1)
    )
    if not np.any(valid_mask):
        raise ValueError("No fully observed finite arrival windows available")

    return {
        "duration_slots": duration_slots,
        "slack_slots": slack_slots,
        "total_steps": total_steps,
        "timestamps": df[TIMESTAMP_COL].iloc[:n_candidates][valid_mask].reset_index(drop=True),
        "folds": df["fold"].iloc[:n_candidates][valid_mask].to_numpy(),
        "actual_windows": np.ascontiguousarray(actual_windows[valid_mask]),
        "lgbm_anchors": np.ascontiguousarray(lgbm_anchors_all[valid_mask]),
        "baseline_anchors": np.ascontiguousarray(base_anchors_all[valid_mask]),
    }


def choose_policy_slots_for_arrivals(
    test_predictions_df: pd.DataFrame,
    duration_hours: int,
    slack_hours: int,
) -> dict[str, Any]:
    """Compute chosen start offsets (in 30-min slots) and realized CO2 for all 4 policies."""
    extracted = _extract_evaluable_arrivals(
        test_predictions_df, duration_hours, slack_hours
    )
    duration_slots = extracted["duration_slots"]
    slack_slots = extracted["slack_slots"]
    total_steps = extracted["total_steps"]
    actual_windows = extracted["actual_windows"]
    n_jobs = actual_windows.shape[0]

    # Causal t_0 forecast trajectories (zero access to future actual_windows)
    baseline_traj = build_piecewise_linear_trajectory(
        extracted["baseline_anchors"], total_steps
    )
    lgbm_traj = build_piecewise_linear_trajectory(
        extracted["lgbm_anchors"], total_steps
    )

    slots: dict[str, np.ndarray] = {
        "immediate": np.zeros(n_jobs, dtype=np.int64),
        "baseline_forecast": _select_optimal_slots_batch(
            baseline_traj, duration_slots, slack_slots
        ),
        "lightgbm_forecast": _select_optimal_slots_batch(
            lgbm_traj, duration_slots, slack_slots
        ),
        "oracle": _select_optimal_slots_batch(
            actual_windows, duration_slots, slack_slots
        ),
    }

    # Score every policy against realized ground-truth window means
    csum_actual = np.concatenate(
        [np.zeros((n_jobs, 1), dtype=np.float64), np.cumsum(actual_windows, axis=1)],
        axis=1,
    )
    realized_window_means = (
        csum_actual[:, duration_slots:] - csum_actual[:, :-duration_slots]
    ) / float(duration_slots)

    job_idx = np.arange(n_jobs)
    realized_co2 = {
        policy: realized_window_means[job_idx, chosen]
        for policy, chosen in slots.items()
    }
    window_forecast_mae = np.mean(np.abs(lgbm_traj - actual_windows), axis=1)

    return {
        "n_jobs": n_jobs,
        "duration_hours": duration_hours,
        "slack_hours": slack_hours,
        "timestamps": extracted["timestamps"],
        "folds": extracted["folds"],
        "slots": slots,
        "realized_co2": realized_co2,
        "window_forecast_mae": window_forecast_mae,
    }


def _bootstrap_policy_metrics(
    imm_co2: np.ndarray,
    orc_co2: np.ndarray,
    pol_co2: np.ndarray,
    delay_hours: np.ndarray,
    slack_hours: int,
    *,
    block_size: int,
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """Compute point estimates and circular block-bootstrap 95% CIs for one policy."""
    n = len(pol_co2)
    regret = np.maximum(0.0, pol_co2 - imm_co2)
    worse_flag = (pol_co2 > (imm_co2 + 1e-9)).astype(np.float64)
    sla_flag = (delay_hours <= float(slack_hours)).astype(np.float64)

    imm_sum = float(np.sum(imm_co2))
    orc_sum = float(np.sum(orc_co2))
    pol_sum = float(np.sum(pol_co2))
    oracle_saving_sum = imm_sum - orc_sum

    pt_reduction = 100.0 * (imm_sum - pol_sum) / imm_sum if imm_sum > 0 else 0.0
    pt_capture = (
        100.0 * (imm_sum - pol_sum) / oracle_saving_sum
        if oracle_saving_sum > 1e-9
        else 0.0
    )
    pt_delay = float(np.mean(delay_hours))
    pt_sla = 100.0 * float(np.mean(sla_flag))
    pt_mean_co2 = float(np.mean(pol_co2))
    pt_p95_regret = float(np.percentile(regret, 95))
    pt_max_regret = float(np.max(regret))
    pt_pct_worse = 100.0 * float(np.mean(worse_flag))

    effective_block = min(block_size, n)
    num_blocks = math.ceil(n / effective_block)
    offsets = np.arange(effective_block, dtype=np.int64)
    rng = np.random.default_rng(seed)

    boot_red = np.empty(n_bootstrap, dtype=np.float64)
    boot_cap = np.empty(n_bootstrap, dtype=np.float64)
    boot_delay = np.empty(n_bootstrap, dtype=np.float64)
    boot_sla = np.empty(n_bootstrap, dtype=np.float64)
    boot_mean_co2 = np.empty(n_bootstrap, dtype=np.float64)
    boot_p95 = np.empty(n_bootstrap, dtype=np.float64)
    boot_worse = np.empty(n_bootstrap, dtype=np.float64)

    batch_size = 200
    pos = 0
    while pos < n_bootstrap:
        cur_batch = min(batch_size, n_bootstrap - pos)
        starts = rng.integers(0, n, size=(cur_batch, num_blocks), dtype=np.int64)
        idx = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(
            cur_batch, -1
        )[:, :n]

        b_imm_sum = np.sum(imm_co2[idx], axis=1)
        b_orc_sum = np.sum(orc_co2[idx], axis=1)
        b_pol_sum = np.sum(pol_co2[idx], axis=1)
        b_orc_sav = b_imm_sum - b_orc_sum

        boot_red[pos : pos + cur_batch] = np.where(
            b_imm_sum > 0.0, 100.0 * (b_imm_sum - b_pol_sum) / b_imm_sum, 0.0
        )
        boot_cap[pos : pos + cur_batch] = np.where(
            b_orc_sav > 1e-9, 100.0 * (b_imm_sum - b_pol_sum) / b_orc_sav, 0.0
        )
        boot_delay[pos : pos + cur_batch] = np.mean(delay_hours[idx], axis=1)
        boot_sla[pos : pos + cur_batch] = 100.0 * np.mean(sla_flag[idx], axis=1)
        boot_mean_co2[pos : pos + cur_batch] = np.mean(pol_co2[idx], axis=1)
        boot_p95[pos : pos + cur_batch] = np.percentile(regret[idx], 95, axis=1)
        boot_worse[pos : pos + cur_batch] = 100.0 * np.mean(worse_flag[idx], axis=1)
        pos += cur_batch

    alpha = 1.0 - confidence
    q_low = (alpha / 2.0) * 100.0
    q_high = (1.0 - alpha / 2.0) * 100.0

    def _pack(point: float, samples: np.ndarray, *, non_negative: bool = False) -> dict[str, float]:
        low = float(np.percentile(samples, q_low))
        high = float(np.percentile(samples, q_high))
        if non_negative:
            point_v = max(0.0, point)
            low_v = max(0.0, min(low, point_v))
            high_v = max(point_v, high)
        else:
            point_v = point
            low_v = min(low, point_v)
            high_v = max(high, point_v)
        return {
            "value": round(point_v, 4),
            "ci_low": round(low_v, 4),
            "ci_high": round(high_v, 4),
        }

    p95_ci = _pack(pt_p95_regret, boot_p95, non_negative=True)
    max_regret_val = round(max(pt_max_regret, p95_ci["value"]), 4)

    return {
        "n_jobs": int(n),
        "co2_reduction_pct": _pack(pt_reduction, boot_red, non_negative=False),
        "avg_delay_hours": _pack(pt_delay, boot_delay, non_negative=True),
        "sla_compliance_pct": _pack(pt_sla, boot_sla, non_negative=True),
        "capture_ratio_pct": _pack(pt_capture, boot_cap, non_negative=False),
        "mean_intensity_gco2_kwh": _pack(pt_mean_co2, boot_mean_co2, non_negative=True),
        "p95_regret_gco2_kwh": p95_ci,
        "max_regret_gco2_kwh": max_regret_val,
        "pct_jobs_worse_than_immediate": _pack(pt_pct_worse, boot_worse, non_negative=True),
    }


def _safe_pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute Pearson r and Spearman rho safely without external stats libs."""
    if len(x) < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0, 0.0
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    if float(np.std(rx)) < 1e-12 or float(np.std(ry)) < 1e-12:
        spearman = 0.0
    else:
        spearman = float(np.corrcoef(rx, ry)[0, 1])
    pearson = float(np.clip(pearson, -1.0, 1.0))
    spearman = float(np.clip(spearman, -1.0, 1.0))
    return pearson, spearman


def compute_regret_correlation(
    sim_arrivals: dict[str, Any],
    *,
    include_scatter: bool = False,
    scatter_points: int = 240,
) -> dict[str, Any]:
    """Correlate t_0 window forecast MAE with LightGBM scheduling regret."""
    f_mae = sim_arrivals["window_forecast_mae"]
    imm = sim_arrivals["realized_co2"]["immediate"]
    orc = sim_arrivals["realized_co2"]["oracle"]
    lgbm = sim_arrivals["realized_co2"]["lightgbm_forecast"]
    folds = sim_arrivals["folds"]

    regret_imm = np.maximum(0.0, lgbm - imm)
    regret_orc = np.maximum(0.0, lgbm - orc)

    p_imm, s_imm = _safe_pearson_and_spearman(f_mae, regret_imm)
    p_orc, s_orc = _safe_pearson_and_spearman(f_mae, regret_orc)

    df_corr = pd.DataFrame(
        {
            "forecast_mae": f_mae,
            "regret_vs_immediate": regret_imm,
            "regret_vs_oracle": regret_orc,
            "worse_than_imm": (lgbm > (imm + 1e-9)).astype(np.float64),
            "fold": folds,
        }
    )
    try:
        df_corr["bin"] = pd.qcut(df_corr["forecast_mae"], q=10, duplicates="drop")
    except ValueError:
        df_corr["bin"] = pd.cut(df_corr["forecast_mae"], bins=min(10, max(1, len(df_corr))))

    decile_bins: list[dict[str, Any]] = []
    for bin_idx, (_, grp) in enumerate(df_corr.groupby("bin", observed=True), start=1):
        decile_bins.append(
            {
                "bin_index": bin_idx,
                "count": int(len(grp)),
                "mae_min": round(float(grp["forecast_mae"].min()), 4),
                "mae_max": round(float(grp["forecast_mae"].max()), 4),
                "mean_forecast_mae": round(float(grp["forecast_mae"].mean()), 4),
                "mean_regret_vs_immediate": round(
                    float(grp["regret_vs_immediate"].mean()), 4
                ),
                "p95_regret_vs_immediate": round(
                    float(np.percentile(grp["regret_vs_immediate"], 95)), 4
                ),
                "mean_regret_vs_oracle": round(
                    float(grp["regret_vs_oracle"].mean()), 4
                ),
                "pct_worse_than_immediate": round(
                    100.0 * float(grp["worse_than_imm"].mean()), 4
                ),
            }
        )

    result: dict[str, Any] = {
        "n_jobs": int(len(f_mae)),
        "pearson_vs_immediate_regret": round(p_imm, 4),
        "spearman_vs_immediate_regret": round(s_imm, 4),
        "pearson_vs_oracle_regret": round(p_orc, 4),
        "spearman_vs_oracle_regret": round(s_orc, 4),
        "decile_bins": decile_bins,
    }

    if include_scatter:
        sorted_df = df_corr.sort_values("forecast_mae").reset_index(drop=True)
        n_sample = min(scatter_points, len(sorted_df))
        sample_idx = np.linspace(0, len(sorted_df) - 1, num=n_sample, dtype=int)
        result["scatter_sample"] = [
            {
                "forecast_mae": round(float(sorted_df.loc[i, "forecast_mae"]), 2),
                "regret_vs_immediate": round(
                    float(sorted_df.loc[i, "regret_vs_immediate"]), 2
                ),
                "regret_vs_oracle": round(
                    float(sorted_df.loc[i, "regret_vs_oracle"]), 2
                ),
                "fold": str(sorted_df.loc[i, "fold"]),
            }
            for i in sample_idx
        ]

    return result


def simulate_configuration(
    test_predictions_df: pd.DataFrame,
    duration_hours: int,
    slack_hours: int,
    *,
    block_size: int = BOOTSTRAP_BLOCK_SIZE,
    n_bootstrap: int = BOOTSTRAP_SAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE_LEVEL,
    seed: int = RANDOM_SEED,
    include_scatter: bool = False,
) -> dict[str, Any]:
    """Evaluate all 4 policies overall and per season for one (duration, slack) config."""
    sim_arrivals = choose_policy_slots_for_arrivals(
        test_predictions_df, duration_hours, slack_hours
    )
    imm_all = sim_arrivals["realized_co2"]["immediate"]
    orc_all = sim_arrivals["realized_co2"]["oracle"]
    folds_arr = sim_arrivals["folds"]

    overall_policies: dict[str, Any] = {}
    for policy in POLICIES:
        pol_all = sim_arrivals["realized_co2"][policy]
        delay_all = sim_arrivals["slots"][policy].astype(np.float64) * (
            INTERVAL_MINUTES / 60.0
        )
        overall_policies[policy] = _bootstrap_policy_metrics(
            imm_all,
            orc_all,
            pol_all,
            delay_all,
            slack_hours,
            block_size=block_size,
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            seed=seed,
        )

    seasonal_policies: dict[str, dict[str, Any]] = {}
    for fold in SEASONAL_FOLDS:
        fold_name = fold["name"]
        mask = folds_arr == fold_name
        if not np.any(mask):
            continue
        seasonal_policies[fold_name] = {}
        imm_f = imm_all[mask]
        orc_f = orc_all[mask]
        for policy in POLICIES:
            pol_f = sim_arrivals["realized_co2"][policy][mask]
            delay_f = sim_arrivals["slots"][policy][mask].astype(np.float64) * (
                INTERVAL_MINUTES / 60.0
            )
            seasonal_policies[fold_name][policy] = _bootstrap_policy_metrics(
                imm_f,
                orc_f,
                pol_f,
                delay_f,
                slack_hours,
                block_size=block_size,
                n_bootstrap=n_bootstrap,
                confidence=confidence,
                seed=seed,
            )

    regret_corr = compute_regret_correlation(
        sim_arrivals, include_scatter=include_scatter
    )
    return {
        "duration_hours": duration_hours,
        "slack_hours": slack_hours,
        "overall": overall_policies,
        "seasonal": seasonal_policies,
        "regret_correlation": regret_corr,
    }


def build_playground_scenarios(
    test_predictions_df: pd.DataFrame, *, curve_slots: int = 56
) -> list[dict[str, Any]]:
    """Extract 8 representative Year-2 arrival scenarios (2 per season) for client-side playground."""
    df = test_predictions_df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    scenarios: list[dict[str, Any]] = []

    lgbm_cols = [ACTUAL_COL, "lgbm_1h", "lgbm_3h", "lgbm_6h", "lgbm_12h", "lgbm_24h"]
    base_cols = [
        ACTUAL_COL,
        "seasonal_naive_24h_1h",
        "seasonal_naive_24h_3h",
        "seasonal_naive_24h_6h",
        "seasonal_naive_24h_12h",
        "seasonal_naive_24h_24h",
    ]

    for fold in SEASONAL_FOLDS:
        fold_name = fold["name"]
        fold_indices = df.index[df["fold"] == fold_name].to_numpy()
        # Keep only candidates with 56 valid actual slots ahead and starting at 00:00Z / 06:00Z / 12:00Z / 18:00Z
        candidates: list[tuple[int, float]] = []
        for idx in fold_indices:
            if idx + curve_slots > len(df):
                continue
            ts = df.loc[idx, TIMESTAMP_COL]
            if ts.minute != 0 or (ts.hour % 6 != 0):
                continue
            window_actual = df.loc[idx : idx + curve_slots - 1, ACTUAL_COL].to_numpy(
                dtype=np.float64
            )
            if not np.all(np.isfinite(window_actual)):
                continue
            anchors_ok = np.all(
                np.isfinite(df.loc[idx, lgbm_cols].to_numpy(dtype=np.float64))
            ) and np.all(
                np.isfinite(df.loc[idx, base_cols].to_numpy(dtype=np.float64))
            )
            if not anchors_ok:
                continue
            swing = float(np.max(window_actual) - np.min(window_actual))
            candidates.append((int(idx), swing))

        if not candidates:
            continue

        candidates_sorted = sorted(candidates, key=lambda item: item[1])
        median_idx, _ = candidates_sorted[len(candidates_sorted) // 2]
        high_idx, _ = candidates_sorted[-1]
        if high_idx == median_idx and len(candidates_sorted) >= 2:
            median_idx = candidates_sorted[0][0]

        picks = [
            ("high_swing", f"{fold_name} High-Swing Window", high_idx),
            ("typical", f"{fold_name} Typical Volatility Window", median_idx),
        ]
        for tag, label, idx in picks:
            actual_curve = [
                round(float(v), 2)
                for v in df.loc[idx : idx + curve_slots - 1, ACTUAL_COL].to_numpy(
                    dtype=np.float64
                )
            ]
            lgbm_anchors = [
                round(float(v), 2)
                for v in df.loc[idx, lgbm_cols].to_numpy(dtype=np.float64)
            ]
            baseline_anchors = [
                round(float(v), 2)
                for v in df.loc[idx, base_cols].to_numpy(dtype=np.float64)
            ]
            scenarios.append(
                {
                    "id": f"{fold_name}_{tag}",
                    "fold": fold_name,
                    "label": label,
                    "arrival_utc": df.loc[idx, TIMESTAMP_COL].strftime(
                        "%Y-%m-%dT%H:%MZ"
                    ),
                    "actual_curve": actual_curve,
                    "lgbm_anchors": lgbm_anchors,
                    "baseline_anchors": baseline_anchors,
                }
            )

    return scenarios


def run_full_simulation(
    test_predictions_df: pd.DataFrame,
    *,
    block_size: int = BOOTSTRAP_BLOCK_SIZE,
    n_bootstrap: int = BOOTSTRAP_SAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE_LEVEL,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run all 12 (duration, slack) simulation configs across Year 2 and build full summary."""
    folds = [fold["name"] for fold in SEASONAL_FOLDS]
    overall_grid: dict[str, Any] = {}
    seasonal_grid: dict[str, dict[str, Any]] = {fold_name: {} for fold_name in folds}
    regret_correlation: dict[str, Any] = {}

    for duration_h in SIM_DURATIONS_HOURS:
        for slack_h in SIM_SLACK_HOURS:
            cfg_key = f"d{duration_h}h_s{slack_h}h"
            is_flagship = duration_h == 2 and slack_h == 12
            res = simulate_configuration(
                test_predictions_df,
                duration_h,
                slack_h,
                block_size=block_size,
                n_bootstrap=n_bootstrap,
                confidence=confidence,
                seed=seed,
                include_scatter=is_flagship,
            )
            overall_grid[cfg_key] = {
                "duration_hours": duration_h,
                "slack_hours": slack_h,
                "policies": res["overall"],
            }
            for fold_name, fold_policies in res["seasonal"].items():
                seasonal_grid[fold_name][cfg_key] = {
                    "duration_hours": duration_h,
                    "slack_hours": slack_h,
                    "policies": fold_policies,
                }
            regret_correlation[cfg_key] = res["regret_correlation"]

    playground_scenarios = build_playground_scenarios(test_predictions_df)

    return {
        "durations_hours": list(SIM_DURATIONS_HOURS),
        "slack_hours": list(SIM_SLACK_HOURS),
        "folds": folds,
        "policies": list(POLICIES),
        "bootstrap": {
            "method": "circular_moving_block",
            "block_size": block_size,
            "n_bootstrap": n_bootstrap,
            "confidence_level": confidence,
            "seed": seed,
        },
        "policy_notes": POLICY_NOTES,
        "overall_grid": overall_grid,
        "seasonal_grid": seasonal_grid,
        "regret_correlation": regret_correlation,
        "workload_presets": WORKLOAD_PRESETS,
        "playground_scenarios": playground_scenarios,
    }


def _fmt_ci(ci_obj: dict[str, float], decimals: int = 2) -> str:
    """Format a CI dict as 'val [low, high]'."""
    return (
        f"{ci_obj['value']:.{decimals}f} "
        f"[{ci_obj['ci_low']:.{decimals}f}, {ci_obj['ci_high']:.{decimals}f}]"
    )


def _df_to_booktabs_tex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Render a publication-grade booktabs LaTeX table."""
    escaped_cols = [str(c).replace("_", r"\_") for c in df.columns]
    align = "l" + "r" * (len(df.columns) - 1)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(escaped_cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = [
            str(val).replace("_", r"\_").replace("%", r"\%")
            for val in row.tolist()
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def export_simulation_paper_tables(
    sim_results: dict[str, Any],
    *,
    paper_dir: Path = PAPER_ARTIFACTS_DIR,
) -> list[Path]:
    """Export simulation overall, seasonal, and tail-regret CSV/LaTeX tables."""
    paper_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Overall simulation grid
    overall_rows: list[dict[str, Any]] = []
    for duration_h in sim_results["durations_hours"]:
        for slack_h in sim_results["slack_hours"]:
            cfg_key = f"d{duration_h}h_s{slack_h}h"
            policies = sim_results["overall_grid"][cfg_key]["policies"]
            for policy in sim_results["policies"]:
                m = policies[policy]
                overall_rows.append(
                    {
                        "duration_h": duration_h,
                        "slack_h": slack_h,
                        "policy": policy,
                        "n_jobs": m["n_jobs"],
                        "co2_reduction_pct_ci95": _fmt_ci(m["co2_reduction_pct"]),
                        "capture_ratio_pct_ci95": _fmt_ci(m["capture_ratio_pct"]),
                        "avg_delay_h_ci95": _fmt_ci(m["avg_delay_hours"]),
                        "sla_compliance_pct": f"{m['sla_compliance_pct']['value']:.2f}",
                    }
                )
    overall_df = pd.DataFrame(overall_rows)
    o_csv = paper_dir / "table_simulation_overall.csv"
    o_tex = paper_dir / "table_simulation_overall.tex"
    overall_df.to_csv(o_csv, index=False)
    o_tex.write_text(
        _df_to_booktabs_tex(
            overall_df,
            "Year-2 Causal Batch Scheduling Performance with 95\\% Block-Bootstrap CIs",
            "tab:simulation_overall",
        ),
        encoding="utf-8",
    )
    written.extend([o_csv, o_tex])

    # 2. Seasonal simulation breakdown (for flagship 2h duration across slacks + all durations at 12h slack, or full 12 configs)
    seasonal_rows: list[dict[str, Any]] = []
    for fold_name in sim_results["folds"]:
        for duration_h in sim_results["durations_hours"]:
            for slack_h in sim_results["slack_hours"]:
                cfg_key = f"d{duration_h}h_s{slack_h}h"
                policies = sim_results["seasonal_grid"][fold_name][cfg_key]["policies"]
                for policy in sim_results["policies"]:
                    m = policies[policy]
                    seasonal_rows.append(
                        {
                            "season": fold_name,
                            "duration_h": duration_h,
                            "slack_h": slack_h,
                            "policy": policy,
                            "n_jobs": m["n_jobs"],
                            "co2_reduction_pct_ci95": _fmt_ci(m["co2_reduction_pct"]),
                            "capture_ratio_pct_ci95": _fmt_ci(m["capture_ratio_pct"]),
                            "avg_delay_h_ci95": _fmt_ci(m["avg_delay_hours"]),
                        }
                    )
    seasonal_df = pd.DataFrame(seasonal_rows)
    s_csv = paper_dir / "table_simulation_seasonal.csv"
    s_tex = paper_dir / "table_simulation_seasonal.tex"
    seasonal_df.to_csv(s_csv, index=False)
    s_tex.write_text(
        _df_to_booktabs_tex(
            seasonal_df,
            "Seasonal Breakdown (Q1--Q4) of Carbon-Aware Scheduling Performance",
            "tab:simulation_seasonal",
        ),
        encoding="utf-8",
    )
    written.extend([s_csv, s_tex])

    # 3. Tail regret & error-regret correlation table
    regret_rows: list[dict[str, Any]] = []
    for duration_h in sim_results["durations_hours"]:
        for slack_h in sim_results["slack_hours"]:
            cfg_key = f"d{duration_h}h_s{slack_h}h"
            policies = sim_results["overall_grid"][cfg_key]["policies"]
            corr = sim_results["regret_correlation"][cfg_key]
            for policy in ("baseline_forecast", "lightgbm_forecast"):
                m = policies[policy]
                regret_rows.append(
                    {
                        "duration_h": duration_h,
                        "slack_h": slack_h,
                        "policy": policy,
                        "p95_regret_ci95": _fmt_ci(m["p95_regret_gco2_kwh"]),
                        "max_regret_gco2_kwh": f"{m['max_regret_gco2_kwh']:.2f}",
                        "pct_worse_than_imm_ci95": _fmt_ci(
                            m["pct_jobs_worse_than_immediate"]
                        ),
                        "spearman_err_regret": (
                            f"{corr['spearman_vs_immediate_regret']:.3f}"
                            if policy == "lightgbm_forecast"
                            else "n/a"
                        ),
                    }
                )
    regret_df = pd.DataFrame(regret_rows)
    r_csv = paper_dir / "table_tail_regret.csv"
    r_tex = paper_dir / "table_tail_regret.tex"
    regret_df.to_csv(r_csv, index=False)
    r_tex.write_text(
        _df_to_booktabs_tex(
            regret_df,
            "Tail Scheduling Regret and Forecast-Error Correlation Across Year-2 Arrivals",
            "tab:tail_regret",
        ),
        encoding="utf-8",
    )
    written.extend([r_csv, r_tex])

    return written


def export_simulation_dashboard_artifact(
    sim_results: dict[str, Any],
    *,
    dashboard_dir: Path = DASHBOARD_ARTIFACTS_DIR,
) -> Path:
    """Validate and write compact simulation.json to dashboard/src/data/artifacts/."""
    out_path = dashboard_dir / "simulation.json"
    write_validated_json(out_path, sim_results, validate_simulation_artifact)
    return out_path
