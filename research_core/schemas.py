"""Strict JSON artifact schema validation and finite-number serialization."""

import json
import math
from pathlib import Path
from typing import Any, Callable


def _assert_finite_number(val: Any, path: str, *, allow_none: bool = False) -> None:
    """Assert value is a finite int/float (excluding bool)."""
    if val is None and allow_none:
        return
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected numeric value at '{path}', got {type(val).__name__}")
    if not math.isfinite(float(val)):
        raise ValueError(f"Non-finite value at '{path}': {val}")


def _assert_non_empty_str(val: Any, path: str) -> None:
    """Assert value is a non-empty string."""
    if not isinstance(val, str) or not val:
        raise ValueError(f"Expected non-empty string at '{path}'")


def _assert_ci_metric(obj: Any, path: str, *, allow_negative: bool = False) -> None:
    """Validate {value, ci_low, ci_high} confidence interval object."""
    if not isinstance(obj, dict):
        raise ValueError(f"Expected CI dict at '{path}'")
    for key in ("value", "ci_low", "ci_high"):
        if key not in obj:
            raise ValueError(f"Missing '{key}' in CI dict at '{path}'")
        _assert_finite_number(obj[key], f"{path}.{key}")
    val = float(obj["value"])
    low = float(obj["ci_low"])
    high = float(obj["ci_high"])
    if not allow_negative and (val < -1e-9 or low < -1e-9 or high < -1e-9):
        raise ValueError(f"Negative metric in non-negative CI at '{path}': {obj}")
    if low - 1e-9 > val or val - 1e-9 > high:
        raise ValueError(f"Invalid CI ordering at '{path}': {low} <= {val} <= {high}")


def _validate_model_horizon_entry(entry: Any, path: str) -> None:
    """Validate evaluation metrics entry for one model and horizon."""
    if not isinstance(entry, dict):
        raise ValueError(f"Expected dict at '{path}'")
    if "n" not in entry or isinstance(entry["n"], bool) or not isinstance(entry["n"], int):
        raise ValueError(f"Expected integer 'n' at '{path}'")
    if entry["n"] <= 0:
        raise ValueError(f"Expected positive sample count 'n' at '{path}', got {entry['n']}")
    for metric_name in ("mae", "rmse", "smape"):
        if metric_name not in entry:
            raise ValueError(f"Missing '{metric_name}' at '{path}'")
        _assert_ci_metric(entry[metric_name], f"{path}.{metric_name}", allow_negative=False)


def validate_metrics_artifact(payload: dict[str, Any]) -> None:
    """Validate metrics.json schema exported for the dashboard."""
    required_keys = (
        "horizons_hours",
        "folds",
        "bootstrap",
        "overall",
        "seasonal",
        "paired_significance",
        "ablation",
        "carbon_roi",
        "feature_importance",
    )
    for key in required_keys:
        if key not in payload:
            raise ValueError(f"metrics.json missing required top-level key '{key}'")

    horizons = payload["horizons_hours"]
    folds = payload["folds"]
    if not isinstance(horizons, list) or not horizons:
        raise ValueError("metrics.json 'horizons_hours' must be a non-empty list")
    if not isinstance(folds, list) or not folds:
        raise ValueError("metrics.json 'folds' must be a non-empty list")

    overall = payload["overall"]
    if not isinstance(overall, dict) or not overall:
        raise ValueError("metrics.json 'overall' must be a non-empty object")
    for h in horizons:
        h_key = f"{h}h"
        if h_key not in overall or not isinstance(overall[h_key], dict):
            raise ValueError(f"metrics.json missing overall['{h_key}']")
        for model_name, entry in overall[h_key].items():
            _validate_model_horizon_entry(entry, f"overall.{h_key}.{model_name}")

    seasonal = payload["seasonal"]
    if not isinstance(seasonal, dict):
        raise ValueError("metrics.json 'seasonal' must be an object")
    for fold_name in folds:
        if fold_name not in seasonal or not isinstance(seasonal[fold_name], dict):
            raise ValueError(f"metrics.json missing seasonal['{fold_name}']")
        for h in horizons:
            h_key = f"{h}h"
            if h_key not in seasonal[fold_name]:
                raise ValueError(f"metrics.json missing seasonal['{fold_name}']['{h_key}']")
            for model_name, entry in seasonal[fold_name][h_key].items():
                _validate_model_horizon_entry(
                    entry, f"seasonal.{fold_name}.{h_key}.{model_name}"
                )

    paired = payload["paired_significance"]
    if not isinstance(paired, dict):
        raise ValueError("metrics.json 'paired_significance' must be an object")
    for h in horizons:
        h_key = f"{h}h"
        if h_key not in paired or not isinstance(paired[h_key], dict):
            raise ValueError(f"metrics.json missing paired_significance['{h_key}']")
        for base_name, diff_entry in paired[h_key].items():
            if not isinstance(diff_entry, dict) or "paired_mae_diff" not in diff_entry:
                raise ValueError(
                    f"Missing paired_mae_diff at paired_significance.{h_key}.{base_name}"
                )
            _assert_ci_metric(
                diff_entry["paired_mae_diff"],
                f"paired_significance.{h_key}.{base_name}.paired_mae_diff",
                allow_negative=True,
            )
            if not isinstance(diff_entry.get("significant_improvement"), bool):
                raise ValueError(
                    f"Expected boolean 'significant_improvement' at paired_significance.{h_key}.{base_name}"
                )

    ablation = payload["ablation"]
    if not isinstance(ablation, list) or not ablation:
        raise ValueError("metrics.json 'ablation' must be a non-empty list")
    for idx, row in enumerate(ablation):
        _assert_non_empty_str(row.get("variant"), f"ablation[{idx}].variant")
        if "horizons" not in row or not isinstance(row["horizons"], dict):
            raise ValueError(f"ablation[{idx}] missing 'horizons'")
        for h in horizons:
            h_key = f"{h}h"
            if h_key not in row["horizons"]:
                raise ValueError(f"ablation[{idx}].horizons missing '{h_key}'")
            h_entry = row["horizons"][h_key]
            _validate_model_horizon_entry(h_entry, f"ablation[{idx}].horizons.{h_key}")
            if "delta_mae_vs_full" in h_entry:
                _assert_ci_metric(
                    h_entry["delta_mae_vs_full"],
                    f"ablation[{idx}].horizons.{h_key}.delta_mae_vs_full",
                    allow_negative=True,
                )

    roi = payload["carbon_roi"]
    if not isinstance(roi, dict):
        raise ValueError("metrics.json 'carbon_roi' must be an object")
    for num_key in (
        "total_train_seconds",
        "mean_model_train_seconds",
        "median_single_sample_inference_ms",
        "cpu_power_upper_bound_watts",
        "train_energy_kwh_upper_bound",
        "train_co2_grams_upper_bound",
        "annual_inference_co2_grams_upper_bound",
        "total_annual_ml_co2_grams_upper_bound",
    ):
        if num_key not in roi:
            raise ValueError(f"carbon_roi missing '{num_key}'")
        _assert_finite_number(roi[num_key], f"carbon_roi.{num_key}")
    _assert_non_empty_str(roi.get("methodology_note"), "carbon_roi.methodology_note")

    feat_imp = payload["feature_importance"]
    if not isinstance(feat_imp, list) or not feat_imp:
        raise ValueError("metrics.json 'feature_importance' must be a non-empty list")
    for idx, item in enumerate(feat_imp):
        _assert_non_empty_str(item.get("feature"), f"feature_importance[{idx}].feature")
        _assert_finite_number(item.get("mean_gain"), f"feature_importance[{idx}].mean_gain")


def validate_forecasts_artifact(payload: dict[str, Any]) -> None:
    """Validate forecasts.json schema exported for the dashboard."""
    for key in ("horizons_hours", "windows", "series"):
        if key not in payload:
            raise ValueError(f"forecasts.json missing required key '{key}'")

    horizons = payload["horizons_hours"]
    windows = payload["windows"]
    series = payload["series"]
    if not isinstance(horizons, list) or not horizons:
        raise ValueError("forecasts.json 'horizons_hours' must be a non-empty list")
    if not isinstance(windows, list) or not windows:
        raise ValueError("forecasts.json 'windows' must be a non-empty list")
    if not isinstance(series, dict):
        raise ValueError("forecasts.json 'series' must be an object")

    for idx, win in enumerate(windows):
        _assert_non_empty_str(win.get("fold"), f"windows[{idx}].fold")
        _assert_non_empty_str(win.get("start_utc"), f"windows[{idx}].start_utc")
        _assert_non_empty_str(win.get("end_utc"), f"windows[{idx}].end_utc")

    for h in horizons:
        h_key = f"{h}h"
        points = series.get(h_key)
        if not isinstance(points, list) or not points:
            raise ValueError(f"forecasts.json series['{h_key}'] must be a non-empty list")
        for idx, pt in enumerate(points):
            _assert_non_empty_str(pt.get("ts"), f"series.{h_key}[{idx}].ts")
            _assert_non_empty_str(pt.get("fold"), f"series.{h_key}[{idx}].fold")
            for req_num in (
                "actual",
                "lgbm",
                "persistence",
                "seasonal_naive_24h",
                "rolling_mean_24h",
                "band_low",
                "band_high",
            ):
                _assert_finite_number(pt.get(req_num), f"series.{h_key}[{idx}].{req_num}")
            _assert_finite_number(
                pt.get("official_forecast_ref"),
                f"series.{h_key}[{idx}].official_forecast_ref",
                allow_none=True,
            )


def validate_metadata_artifact(payload: dict[str, Any]) -> None:
    """Validate metadata.json schema exported for the dashboard."""
    required_keys = (
        "dataset_window",
        "processed_parquet_sha256",
        "gap_audit",
        "splits_summary",
        "feature_groups",
        "baseline_notes",
        "guardrails_status",
    )
    for key in required_keys:
        if key not in payload:
            raise ValueError(f"metadata.json missing required key '{key}'")

    _assert_non_empty_str(payload["processed_parquet_sha256"], "processed_parquet_sha256")
    for dict_key in (
        "dataset_window",
        "gap_audit",
        "splits_summary",
        "feature_groups",
        "baseline_notes",
        "guardrails_status",
    ):
        if not isinstance(payload[dict_key], dict) or not payload[dict_key]:
            raise ValueError(f"metadata.json '{dict_key}' must be a non-empty object")


def _validate_sim_policy_entry(entry: Any, path: str) -> None:
    """Validate a single policy simulation metrics block."""
    if not isinstance(entry, dict):
        raise ValueError(f"Expected dict at '{path}'")
    if "n_jobs" not in entry or isinstance(entry["n_jobs"], bool) or not isinstance(entry["n_jobs"], int):
        raise ValueError(f"Expected int 'n_jobs' at '{path}'")
    if entry["n_jobs"] <= 0:
        raise ValueError(f"Expected positive 'n_jobs' at '{path}'")

    _assert_ci_metric(entry.get("co2_reduction_pct"), f"{path}.co2_reduction_pct", allow_negative=True)
    _assert_ci_metric(entry.get("avg_delay_hours"), f"{path}.avg_delay_hours", allow_negative=False)
    _assert_ci_metric(entry.get("sla_compliance_pct"), f"{path}.sla_compliance_pct", allow_negative=False)
    sla_val = float(entry["sla_compliance_pct"]["value"])
    if sla_val < 0.0 or sla_val > 100.0:
        raise ValueError(f"SLA compliance out of [0, 100] at '{path}': {sla_val}")
    _assert_ci_metric(entry.get("capture_ratio_pct"), f"{path}.capture_ratio_pct", allow_negative=True)
    _assert_ci_metric(entry.get("mean_intensity_gco2_kwh"), f"{path}.mean_intensity_gco2_kwh", allow_negative=False)
    _assert_ci_metric(entry.get("p95_regret_gco2_kwh"), f"{path}.p95_regret_gco2_kwh", allow_negative=False)
    _assert_finite_number(entry.get("max_regret_gco2_kwh"), f"{path}.max_regret_gco2_kwh")
    if float(entry["max_regret_gco2_kwh"]) + 1e-9 < float(entry["p95_regret_gco2_kwh"]["value"]):
        raise ValueError(f"max_regret_gco2_kwh < p95_regret_gco2_kwh at '{path}'")
    _assert_ci_metric(
        entry.get("pct_jobs_worse_than_immediate"),
        f"{path}.pct_jobs_worse_than_immediate",
        allow_negative=False,
    )


def validate_simulation_artifact(payload: dict[str, Any]) -> None:
    """Validate simulation.json schema exported for the dashboard."""
    required_keys = (
        "durations_hours",
        "slack_hours",
        "folds",
        "policies",
        "bootstrap",
        "policy_notes",
        "overall_grid",
        "seasonal_grid",
        "regret_correlation",
        "workload_presets",
        "playground_scenarios",
    )
    for key in required_keys:
        if key not in payload:
            raise ValueError(f"simulation.json missing required key '{key}'")

    durations = payload["durations_hours"]
    slacks = payload["slack_hours"]
    folds = payload["folds"]
    policies = payload["policies"]
    if not isinstance(durations, list) or not durations:
        raise ValueError("simulation.json 'durations_hours' must be a non-empty list")
    if not isinstance(slacks, list) or not slacks:
        raise ValueError("simulation.json 'slack_hours' must be a non-empty list")
    if not isinstance(folds, list) or not folds:
        raise ValueError("simulation.json 'folds' must be a non-empty list")
    if not isinstance(policies, list) or not policies:
        raise ValueError("simulation.json 'policies' must be a non-empty list")

    overall_grid = payload["overall_grid"]
    seasonal_grid = payload["seasonal_grid"]
    regret_corr = payload["regret_correlation"]
    if not isinstance(overall_grid, dict) or not isinstance(seasonal_grid, dict) or not isinstance(regret_corr, dict):
        raise ValueError("overall_grid, seasonal_grid, regret_correlation must be objects")

    for d_h in durations:
        for s_h in slacks:
            cfg_key = f"d{d_h}h_s{s_h}h"
            cfg_entry = overall_grid.get(cfg_key)
            if not isinstance(cfg_entry, dict) or not isinstance(cfg_entry.get("policies"), dict):
                raise ValueError(f"Missing overall_grid['{cfg_key}'].policies")
            for policy in policies:
                _validate_sim_policy_entry(
                    cfg_entry["policies"].get(policy),
                    f"overall_grid.{cfg_key}.policies.{policy}",
                )

            corr_entry = regret_corr.get(cfg_key)
            if not isinstance(corr_entry, dict):
                raise ValueError(f"Missing regret_correlation['{cfg_key}']")
            for corr_key in (
                "pearson_vs_immediate_regret",
                "spearman_vs_immediate_regret",
                "pearson_vs_oracle_regret",
                "spearman_vs_oracle_regret",
            ):
                _assert_finite_number(corr_entry.get(corr_key), f"regret_correlation.{cfg_key}.{corr_key}")
                val = float(corr_entry[corr_key])
                if val < -1.000001 or val > 1.000001:
                    raise ValueError(f"Correlation out of [-1, 1] at {cfg_key}.{corr_key}: {val}")
            bins = corr_entry.get("decile_bins")
            if not isinstance(bins, list) or not bins:
                raise ValueError(f"Missing decile_bins in regret_correlation.{cfg_key}")

    for fold_name in folds:
        fold_entry = seasonal_grid.get(fold_name)
        if not isinstance(fold_entry, dict):
            raise ValueError(f"Missing seasonal_grid['{fold_name}']")
        for d_h in durations:
            for s_h in slacks:
                cfg_key = f"d{d_h}h_s{s_h}h"
                cfg_entry = fold_entry.get(cfg_key)
                if not isinstance(cfg_entry, dict) or not isinstance(cfg_entry.get("policies"), dict):
                    raise ValueError(f"Missing seasonal_grid.{fold_name}.{cfg_key}.policies")
                for policy in policies:
                    _validate_sim_policy_entry(
                        cfg_entry["policies"].get(policy),
                        f"seasonal_grid.{fold_name}.{cfg_key}.policies.{policy}",
                    )

    scenarios = payload["playground_scenarios"]
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("simulation.json 'playground_scenarios' must be a non-empty list")
    for idx, sc in enumerate(scenarios):
        _assert_non_empty_str(sc.get("id"), f"playground_scenarios[{idx}].id")
        _assert_non_empty_str(sc.get("fold"), f"playground_scenarios[{idx}].fold")
        _assert_non_empty_str(sc.get("label"), f"playground_scenarios[{idx}].label")
        _assert_non_empty_str(sc.get("arrival_utc"), f"playground_scenarios[{idx}].arrival_utc")
        actual_curve = sc.get("actual_curve")
        lgbm_anchors = sc.get("lgbm_anchors")
        base_anchors = sc.get("baseline_anchors")
        if not isinstance(actual_curve, list) or len(actual_curve) != 56:
            raise ValueError(f"playground_scenarios[{idx}].actual_curve must have length 56")
        if not isinstance(lgbm_anchors, list) or len(lgbm_anchors) != 6:
            raise ValueError(f"playground_scenarios[{idx}].lgbm_anchors must have length 6")
        if not isinstance(base_anchors, list) or len(base_anchors) != 6:
            raise ValueError(f"playground_scenarios[{idx}].baseline_anchors must have length 6")
        for v_i, val in enumerate(actual_curve):
            _assert_finite_number(val, f"playground_scenarios[{idx}].actual_curve[{v_i}]")
        for v_i, val in enumerate(lgbm_anchors):
            _assert_finite_number(val, f"playground_scenarios[{idx}].lgbm_anchors[{v_i}]")
        for v_i, val in enumerate(base_anchors):
            _assert_finite_number(val, f"playground_scenarios[{idx}].baseline_anchors[{v_i}]")


def write_validated_json(
    path: Path,
    payload: dict[str, Any],
    validator: Callable[[dict[str, Any]], None],
) -> None:
    """Validate payload strictly and write deterministic JSON with NaN forbidden."""
    validator(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    path.write_text(serialized, encoding="utf-8")
