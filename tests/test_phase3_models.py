"""Offline unit tests for Phase 3 baselines, LightGBM determinism, CIs, ROI, and schemas."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from research_core.config import (
    ACTUAL_COL,
    HORIZONS_HOURS,
    OFFICIAL_FORECAST_REF_COL,
    TIMESTAMP_COL,
)
from research_core.data.preprocess import preprocess_carbon_data
from research_core.features.causal_features import (
    ALL_FEATURE_COLUMNS,
    build_causal_features_and_targets,
)
from research_core.models.baselines import compute_causal_baselines
from research_core.models.evaluate import (
    compute_carbon_roi,
    paired_block_bootstrap_ci,
)
from research_core.models.train_lgbm import (
    train_single_lgbm,
    validate_feature_columns,
)
from research_core.schemas import (
    validate_forecasts_artifact,
    validate_metadata_artifact,
    validate_metrics_artifact,
    write_validated_json,
)


def _make_synthetic_features(periods: int = 800) -> pd.DataFrame:
    """Create a synthetic feature/target DataFrame for offline Phase 3 tests."""
    ts = pd.date_range("2024-01-01T00:00Z", periods=periods, freq="30min", tz="UTC")
    idx = np.arange(periods, dtype=np.float64)
    actual = 160.0 + 45.0 * np.sin(2.0 * np.pi * idx / 48.0) + 15.0 * np.cos(
        2.0 * np.pi * idx / 336.0
    )
    raw_df = pd.DataFrame(
        {
            TIMESTAMP_COL: ts,
            "timestamp_to_utc": ts + pd.Timedelta(minutes=30),
            ACTUAL_COL: actual,
            OFFICIAL_FORECAST_REF_COL: actual + 3.0,
            "intensity_index": ["moderate"] * periods,
        }
    )
    end_utc = (ts[-1] + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ")
    proc_df, _ = preprocess_carbon_data(
        raw_df, start_utc="2024-01-01T00:00Z", end_utc=end_utc
    )
    return build_causal_features_and_targets(proc_df)


def test_causal_baselines_future_perturbation_invariance() -> None:
    """Baselines at t <= t_cut must be invariant to future perturbations; 24h seasonal == persistence."""
    base_feat = _make_synthetic_features(periods=600)
    base_baselines = compute_causal_baselines(base_feat)

    # At h=24h, y(t + 24h - 24h) == y(t) == persistence
    pd.testing.assert_series_equal(
        base_baselines["seasonal_naive_24h_24h"],
        base_baselines["persistence_24h"],
        check_names=False,
        check_exact=True,
    )

    cut_idx = 450
    perturbed_feat = base_feat.copy(deep=True)
    perturbed_feat.loc[cut_idx + 1 :, "lag_0"] = 99999.0
    perturbed_feat.loc[cut_idx + 1 :, "roll_mean_24h"] = 99999.0
    perturbed_baselines = compute_causal_baselines(perturbed_feat)

    pd.testing.assert_frame_equal(
        base_baselines.iloc[: cut_idx + 1],
        perturbed_baselines.iloc[: cut_idx + 1],
        check_exact=True,
    )


def test_train_single_lgbm_rejects_forbidden_columns() -> None:
    """train_single_lgbm and validate_feature_columns must reject exogenous/target columns."""
    feat_df = _make_synthetic_features(periods=600)
    train_df = feat_df.iloc[336:500].dropna(subset=["target_1h"]).copy()
    val_df = feat_df.iloc[500:580].dropna(subset=["target_1h"]).copy()

    with pytest.raises(ValueError, match="Forbidden"):
        validate_feature_columns([*ALL_FEATURE_COLUMNS, OFFICIAL_FORECAST_REF_COL])

    with pytest.raises(ValueError, match="Forbidden"):
        train_single_lgbm(
            train_df,
            val_df,
            [*ALL_FEATURE_COLUMNS, "target_3h"],
            "target_1h",
            num_boost_round=10,
        )


def test_train_single_lgbm_deterministic_and_native_txt(tmp_path: Path) -> None:
    """Identical seeds yield identical predictions; native .txt reload matches bit-for-bit."""
    feat_df = _make_synthetic_features(periods=700)
    train_df = feat_df.iloc[336:550].dropna(subset=["target_1h"]).copy()
    val_df = feat_df.iloc[550:650].dropna(subset=["target_1h"]).copy()
    test_x = feat_df.iloc[650:680][list(ALL_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)

    booster_a, _ = train_single_lgbm(
        train_df, val_df, ALL_FEATURE_COLUMNS, "target_1h", num_boost_round=50
    )
    booster_b, _ = train_single_lgbm(
        train_df, val_df, ALL_FEATURE_COLUMNS, "target_1h", num_boost_round=50
    )

    preds_a = booster_a.predict(test_x, num_iteration=booster_a.best_iteration)
    preds_b = booster_b.predict(test_x, num_iteration=booster_b.best_iteration)
    np.testing.assert_array_equal(preds_a, preds_b)

    txt_path = tmp_path / "lgbm_test_h1h.txt"
    booster_a.save_model(str(txt_path))
    reloaded = lgb.Booster(model_file=str(txt_path))
    preds_reloaded = reloaded.predict(test_x, num_iteration=booster_a.best_iteration)
    np.testing.assert_allclose(preds_a, preds_reloaded, rtol=1e-12, atol=1e-12)


def test_paired_block_bootstrap_ci_and_significance() -> None:
    """Verify paired block-bootstrap CI ordering, determinism, and significance detection."""
    rng = np.random.default_rng(123)
    y_true = 150.0 + 25.0 * np.sin(np.arange(300) / 8.0)
    y_lgbm = y_true + rng.normal(0.0, 2.0, size=300)
    y_base = y_true + rng.normal(0.0, 12.0, size=300)

    res1 = paired_block_bootstrap_ci(
        y_true, y_base, y_pred_ref=y_lgbm, block_size=24, n_bootstrap=200, seed=42
    )
    res2 = paired_block_bootstrap_ci(
        y_true, y_base, y_pred_ref=y_lgbm, block_size=24, n_bootstrap=200, seed=42
    )
    assert res1 == res2
    assert res1["n"] == 300
    for key in ("mae", "rmse", "smape"):
        ci = res1[key]
        assert ci["ci_low"] <= ci["value"] <= ci["ci_high"]
    assert res1["paired_mae_diff"]["value"] > 0.0
    assert res1["paired_mae_diff"]["ci_low"] > 0.0
    assert res1["significant_improvement"] is True


def test_carbon_roi_analytical_formula() -> None:
    """Verify exact analytical 65W upper-bound kWh and gCO2 calculation."""
    telemetry = {
        "model_count": 20,
        "total_train_seconds": 36.0,
        "median_single_sample_inference_ms": 0.5,
        "mean_batch_per_sample_ms": 0.01,
    }
    test_df = pd.DataFrame({ACTUAL_COL: [100.0, 200.0]})
    roi = compute_carbon_roi(telemetry, test_df, cpu_power_watts=65.0)

    # 65W * (36 / 3600)h = 0.65 Wh = 0.00065 kWh; * 150 gCO2/kWh = 0.0975 gCO2
    assert roi["mean_year2_intensity_gco2_kwh"] == pytest.approx(150.0)
    assert roi["train_energy_kwh_upper_bound"] == pytest.approx(0.00065, abs=1e-6)
    assert roi["train_co2_grams_upper_bound"] == pytest.approx(0.0975, abs=1e-4)
    assert roi["annual_inference_predictions"] == 2 * len(HORIZONS_HOURS)


def test_schema_validators_accept_valid_and_reject_invalid(tmp_path: Path) -> None:
    """Verify strict schema validators pass valid payloads and reject NaN/bad CIs."""
    ci_ok = {"value": 5.0, "ci_low": 4.0, "ci_high": 6.0}
    model_ok = {"n": 100, "mae": ci_ok, "rmse": ci_ok, "smape": ci_ok}
    metrics_payload = {
        "horizons_hours": [1],
        "folds": ["Q1_Winter"],
        "bootstrap": {"block_size": 48, "n_bootstrap": 1000},
        "overall": {"1h": {"lgbm": model_ok}},
        "seasonal": {"Q1_Winter": {"1h": {"lgbm": model_ok}}},
        "paired_significance": {
            "1h": {
                "persistence": {
                    "n": 100,
                    "paired_mae_diff": {"value": 2.0, "ci_low": 1.0, "ci_high": 3.0},
                    "significant_improvement": True,
                }
            }
        },
        "ablation": [
            {
                "variant": "Full",
                "horizons": {
                    "1h": {
                        **model_ok,
                        "delta_mae_vs_full": {"value": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                    }
                },
            }
        ],
        "carbon_roi": {
            "total_train_seconds": 1.0,
            "mean_model_train_seconds": 0.05,
            "median_single_sample_inference_ms": 0.2,
            "cpu_power_upper_bound_watts": 65.0,
            "train_energy_kwh_upper_bound": 0.001,
            "train_co2_grams_upper_bound": 0.1,
            "annual_inference_co2_grams_upper_bound": 0.2,
            "total_annual_ml_co2_grams_upper_bound": 0.3,
            "methodology_note": "65W upper bound",
        },
        "feature_importance": [{"feature": "lag_0", "mean_gain": 12.5}],
    }
    out_path = tmp_path / "metrics.json"
    write_validated_json(out_path, metrics_payload, validate_metrics_artifact)
    assert out_path.exists()

    bad_metrics = dict(metrics_payload)
    bad_metrics["overall"] = {
        "1h": {
            "lgbm": {
                "n": 100,
                "mae": {"value": float("nan"), "ci_low": 4.0, "ci_high": 6.0},
                "rmse": ci_ok,
                "smape": ci_ok,
            }
        }
    }
    with pytest.raises(ValueError, match="Non-finite"):
        validate_metrics_artifact(bad_metrics)

    forecasts_payload = {
        "horizons_hours": [1],
        "windows": [
            {
                "fold": "Q1_Winter",
                "start_utc": "2025-02-01T00:00Z",
                "end_utc": "2025-02-08T00:00Z",
            }
        ],
        "series": {
            "1h": [
                {
                    "ts": "2025-02-01T00:00Z",
                    "fold": "Q1_Winter",
                    "actual": 150.0,
                    "lgbm": 148.0,
                    "persistence": 152.0,
                    "seasonal_naive_24h": 140.0,
                    "rolling_mean_24h": 145.0,
                    "official_forecast_ref": None,
                    "band_low": 138.0,
                    "band_high": 158.0,
                }
            ]
        },
    }
    validate_forecasts_artifact(forecasts_payload)

    metadata_payload = {
        "dataset_window": {"start_utc": "2024-01-01T00:00Z"},
        "processed_parquet_sha256": "abc123",
        "gap_audit": {"gap_count": 1},
        "splits_summary": {"Q1_Winter": {}},
        "feature_groups": {"cyclical_time": ["tod_sin"]},
        "baseline_notes": {"persistence": "causal"},
        "guardrails_status": {"ast_security_gate": "verified"},
    }
    validate_metadata_artifact(metadata_payload)
