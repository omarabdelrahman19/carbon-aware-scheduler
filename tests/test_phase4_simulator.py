"""Offline unit tests for Phase 4 causal scheduling simulator and carbon-advisor CLI."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from research_core.cli import carbon_advisor
from research_core.config import (
    ACTUAL_COL,
    ALLOWED_API_BASE_URL,
    HORIZONS_HOURS,
    OFFICIAL_FORECAST_REF_COL,
    TIMESTAMP_COL,
)
from research_core.data.preprocess import preprocess_carbon_data
from research_core.features.causal_features import (
    ALL_FEATURE_COLUMNS,
    build_causal_features_and_targets,
)
from research_core.models.train_lgbm import train_single_lgbm
from research_core.schemas import validate_simulation_artifact
from research_core.simulation.scheduler import (
    build_piecewise_linear_trajectory,
    choose_policy_slots_for_arrivals,
    compute_regret_correlation,
    select_optimal_slot,
    simulate_configuration,
    validate_duration_and_slack_hours,
)


def _make_synthetic_test_predictions(periods: int = 300) -> pd.DataFrame:
    """Build synthetic Year-2 test predictions across Q1_Winter and Q2_Spring."""
    ts = pd.date_range("2025-03-29T00:00Z", periods=periods, freq="30min", tz="UTC")
    idx = np.arange(periods, dtype=np.float64)
    actual = 160.0 + 60.0 * np.sin(2.0 * np.pi * idx / 48.0) + 15.0 * np.cos(
        2.0 * np.pi * idx / 96.0
    )
    folds = [
        "Q1_Winter" if t < pd.Timestamp("2025-04-01T00:00Z") else "Q2_Spring"
        for t in ts
    ]
    df = pd.DataFrame(
        {
            TIMESTAMP_COL: ts,
            "fold": folds,
            ACTUAL_COL: actual,
        }
    )
    for h in HORIZONS_HOURS:
        steps = h * 2
        future_actual = np.roll(actual, -steps)
        # LightGBM has small noise; seasonal naive has larger noise
        df[f"lgbm_{h}h"] = future_actual + 4.0 * np.sin(idx + h)
        df[f"seasonal_naive_24h_{h}h"] = future_actual + 28.0 * np.cos(idx + h)
    return df


def _create_synthetic_advisor_env(tmp_path: Path) -> tuple[Path, Path]:
    """Create synthetic processed Parquet + native .txt LightGBM boosters in tmp_path."""
    periods = 700
    ts = pd.date_range("2025-01-01T00:00Z", periods=periods, freq="30min", tz="UTC")
    idx = np.arange(periods, dtype=np.float64)
    actual = 150.0 + 45.0 * np.sin(2.0 * np.pi * idx / 48.0)
    raw_df = pd.DataFrame(
        {
            TIMESTAMP_COL: ts,
            "timestamp_to_utc": ts + pd.Timedelta(minutes=30),
            ACTUAL_COL: actual,
            OFFICIAL_FORECAST_REF_COL: actual + 2.0,
            "intensity_index": ["moderate"] * periods,
        }
    )
    end_utc = (ts[-1] + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ")
    proc_df, _ = preprocess_carbon_data(
        raw_df, start_utc="2025-01-01T00:00Z", end_utc=end_utc
    )
    processed_path = tmp_path / "processed.parquet"
    proc_df.to_parquet(processed_path, index=False)

    feat_df = build_causal_features_and_targets(proc_df)
    train_df = feat_df.iloc[336:560].dropna(subset=["target_24h"]).copy()
    val_df = feat_df.iloc[560:640].dropna(subset=["target_24h"]).copy()

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for h in HORIZONS_HOURS:
        booster, _ = train_single_lgbm(
            train_df,
            val_df,
            ALL_FEATURE_COLUMNS,
            f"target_{h}h",
            num_boost_round=25,
        )
        booster.save_model(str(models_dir / f"lgbm_Q1_Winter_h{h}h.txt"))
        booster.save_model(str(models_dir / f"lgbm_Q4_Autumn_h{h}h.txt"))

    return processed_path, models_dir


def test_piecewise_linear_trajectory_and_flat_clamp() -> None:
    """Verify linear interpolation at 0..48 and flat clamping past 24h (step 48)."""
    anchors = np.array([100.0, 120.0, 160.0, 100.0, 220.0, 80.0], dtype=np.float64)
    traj_1d = build_piecewise_linear_trajectory(anchors, total_steps=56)
    traj_2d = build_piecewise_linear_trajectory(anchors[None, :], total_steps=56)

    assert traj_1d.shape == (56,)
    assert traj_2d.shape == (1, 56)
    np.testing.assert_allclose(traj_1d, traj_2d[0], rtol=1e-12, atol=1e-12)

    # Exact anchor hits
    assert traj_1d[0] == pytest.approx(100.0)
    assert traj_1d[2] == pytest.approx(120.0)
    assert traj_1d[6] == pytest.approx(160.0)
    assert traj_1d[12] == pytest.approx(100.0)
    assert traj_1d[24] == pytest.approx(220.0)
    assert traj_1d[48] == pytest.approx(80.0)
    # Midpoint between step 0 (100) and step 2 (120)
    assert traj_1d[1] == pytest.approx(110.0)
    # Flat clamp past step 48
    assert np.all(traj_1d[48:] == 80.0)


def test_select_optimal_slot_and_tie_breaking() -> None:
    """Verify argmin window selection and earliest-slot tie-breaking within slack."""
    traj = np.array([200.0, 100.0, 100.0, 150.0, 100.0, 100.0, 50.0, 50.0])
    # Duration = 2 slots (1h), Slack = 4 slots (2h):
    # delta=1 -> [100, 100], delta=4 -> [100, 100]; earliest tie-break picks delta=1
    assert select_optimal_slot(traj, duration_slots=2, slack_slots=4) == 1
    # Duration = 2, Slack = 6 slots (3h): delta=6 -> [50, 50] wins
    assert select_optimal_slot(traj, duration_slots=2, slack_slots=6) == 6


def test_oracle_upper_bound_and_tail_regret_invariants() -> None:
    """Verify Oracle >= any causal policy CO2 reduction and regret math invariants."""
    df = _make_synthetic_test_predictions(periods=300)
    res = simulate_configuration(
        df, duration_hours=2, slack_hours=12, block_size=24, n_bootstrap=100, seed=42
    )
    overall = res["overall"]

    imm = overall["immediate"]
    lgbm = overall["lightgbm_forecast"]
    orc = overall["oracle"]

    assert imm["co2_reduction_pct"]["value"] == 0.0
    assert imm["avg_delay_hours"]["value"] == 0.0
    assert imm["p95_regret_gco2_kwh"]["value"] == 0.0
    assert imm["pct_jobs_worse_than_immediate"]["value"] == 0.0

    assert orc["capture_ratio_pct"]["value"] == pytest.approx(100.0)
    assert orc["p95_regret_gco2_kwh"]["value"] == 0.0
    assert orc["pct_jobs_worse_than_immediate"]["value"] == 0.0
    assert orc["co2_reduction_pct"]["value"] >= lgbm["co2_reduction_pct"]["value"]

    assert 0.0 <= lgbm["p95_regret_gco2_kwh"]["value"] <= lgbm["max_regret_gco2_kwh"]
    assert 0.0 <= lgbm["pct_jobs_worse_than_immediate"]["value"] <= 100.0
    assert lgbm["sla_compliance_pct"]["value"] == pytest.approx(100.0)


def test_error_regret_correlation_and_decile_bins() -> None:
    """Verify Pearson/Spearman bounds and non-empty decile bin aggregation."""
    df = _make_synthetic_test_predictions(periods=300)
    arrivals = choose_policy_slots_for_arrivals(df, duration_hours=2, slack_hours=12)
    corr = compute_regret_correlation(arrivals, include_scatter=True, scatter_points=50)

    assert corr["n_jobs"] == arrivals["n_jobs"]
    assert -1.0 <= corr["pearson_vs_immediate_regret"] <= 1.0
    assert -1.0 <= corr["spearman_vs_immediate_regret"] <= 1.0
    assert len(corr["decile_bins"]) >= 5
    assert len(corr["scatter_sample"]) == 50


def test_simulation_schema_validator_accepts_and_rejects() -> None:
    """Verify validate_simulation_artifact accepts valid outputs and rejects invalid ones."""
    ci = {"value": 10.0, "ci_low": 8.0, "ci_high": 12.0}
    pol_entry = {
        "n_jobs": 100,
        "co2_reduction_pct": ci,
        "avg_delay_hours": {"value": 3.0, "ci_low": 2.5, "ci_high": 3.5},
        "sla_compliance_pct": {"value": 100.0, "ci_low": 100.0, "ci_high": 100.0},
        "capture_ratio_pct": {"value": 75.0, "ci_low": 70.0, "ci_high": 80.0},
        "mean_intensity_gco2_kwh": {"value": 120.0, "ci_low": 115.0, "ci_high": 125.0},
        "p95_regret_gco2_kwh": {"value": 5.0, "ci_low": 4.0, "ci_high": 6.0},
        "max_regret_gco2_kwh": 12.0,
        "pct_jobs_worse_than_immediate": {"value": 6.0, "ci_low": 4.0, "ci_high": 8.0},
    }
    valid_payload = {
        "durations_hours": [1],
        "slack_hours": [2],
        "folds": ["Q1_Winter"],
        "policies": ["immediate"],
        "bootstrap": {"block_size": 48, "n_bootstrap": 1000},
        "policy_notes": {"immediate": "baseline"},
        "overall_grid": {
            "d1h_s2h": {
                "duration_hours": 1,
                "slack_hours": 2,
                "policies": {"immediate": pol_entry},
            }
        },
        "seasonal_grid": {
            "Q1_Winter": {
                "d1h_s2h": {
                    "duration_hours": 1,
                    "slack_hours": 2,
                    "policies": {"immediate": pol_entry},
                }
            }
        },
        "regret_correlation": {
            "d1h_s2h": {
                "n_jobs": 100,
                "pearson_vs_immediate_regret": 0.25,
                "spearman_vs_immediate_regret": 0.30,
                "pearson_vs_oracle_regret": 0.40,
                "spearman_vs_oracle_regret": 0.45,
                "decile_bins": [{"bin_index": 1, "count": 10}],
            }
        },
        "workload_presets": {"ml-training": {"duration_hours": 4}},
        "playground_scenarios": [
            {
                "id": "Q1_Winter_typical",
                "fold": "Q1_Winter",
                "label": "Typical",
                "arrival_utc": "2025-01-10T00:00Z",
                "actual_curve": [100.0] * 56,
                "lgbm_anchors": [100.0] * 6,
                "baseline_anchors": [100.0] * 6,
            }
        ],
    }
    validate_simulation_artifact(valid_payload)

    bad_payload = json.loads(json.dumps(valid_payload))
    bad_payload["playground_scenarios"][0]["actual_curve"] = [100.0] * 10
    with pytest.raises(ValueError, match="length 56"):
        validate_simulation_artifact(bad_payload)


def test_carbon_advisor_offline_recommendation_and_snippets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify carbon-advisor offline mode loads .txt models and emits valid schedule & snippets."""
    processed_path, models_dir = _create_synthetic_advisor_env(tmp_path)

    rec = carbon_advisor.recommend_schedule_offline(
        duration_hours=2,
        slack_hours=12,
        power_watts=350.0,
        preset_name="ml-training",
        at_utc="2025-01-12T12:00Z",
        processed_path=processed_path,
        models_dir=models_dir,
    )

    assert rec["mode"] == "offline"
    assert rec["model_fold"] == "Q1_Winter"
    assert rec["arrival_utc"] == "2025-01-12T12:00Z"
    assert 0.0 <= rec["delay_hours"] <= 12.0
    assert rec["estimated_co2_saved_grams"] >= 0.0
    assert "linux_cron" in rec["snippets"]
    assert "schtasks" in rec["snippets"]["windows_task_scheduler"]
    assert "cron:" in rec["snippets"]["github_actions_yaml"]

    monkeypatch.setattr(carbon_advisor, "PROCESSED_PARQUET_PATH", processed_path)
    monkeypatch.setattr(carbon_advisor, "MODELS_DIR", models_dir)
    rc = carbon_advisor.main(
        ["--mode", "offline", "--preset", "etl-batch", "--at", "2025-01-12T12:00Z", "--json"]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["preset"] == "etl-batch"
    assert cli_out["duration_hours"] == 2


def test_carbon_advisor_live_uses_only_allowlisted_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify live mode uses strictly the allowlisted UK Carbon Intensity API URL."""
    _, models_dir = _create_synthetic_advisor_env(tmp_path)
    captured_urls: list[str] = []

    ref_now = datetime(2026, 1, 10, 12, 15, tzinfo=timezone.utc)
    start_dt = datetime(2026, 1, 2, 12, 30, tzinfo=timezone.utc)
    records = []
    for step in range(8 * 48):
        t_from = pd.Timestamp(start_dt) + pd.Timedelta(minutes=30 * step)
        t_to = t_from + pd.Timedelta(minutes=30)
        val = 140.0 + 40.0 * np.sin(2.0 * np.pi * step / 48.0)
        records.append(
            {
                "from": t_from.strftime("%Y-%m-%dT%H:%MZ"),
                "to": t_to.strftime("%Y-%m-%dT%H:%MZ"),
                "intensity": {"forecast": val, "actual": val, "index": "moderate"},
            }
        )

    def _fake_fetch_json_bounded(session: Any, url: str, **kwargs: Any) -> dict[str, Any]:
        del session, kwargs
        captured_urls.append(url)
        return {"data": records}

    monkeypatch.setattr(carbon_advisor, "fetch_json_bounded", _fake_fetch_json_bounded)
    rec = carbon_advisor.recommend_schedule_live(
        duration_hours=2,
        slack_hours=12,
        power_watts=250.0,
        preset_name="etl-batch",
        now_utc=ref_now,
        models_dir=models_dir,
    )

    assert len(captured_urls) == 1
    assert captured_urls[0].startswith(ALLOWED_API_BASE_URL)
    assert rec["mode"] == "live"
    assert rec["model_fold"] == "Q4_Autumn"
    assert 0.0 <= rec["delay_hours"] <= 12.0


def test_schedule_bounds_valid_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify exact valid boundary values for duration (1, 12) and slack (0, 24)."""
    traj = np.linspace(200.0, 100.0, 100, dtype=np.float64)
    assert select_optimal_slot(traj, duration_slots=2, slack_slots=0) == 0
    assert select_optimal_slot(traj, duration_slots=24, slack_slots=0) == 0
    assert select_optimal_slot(traj, duration_slots=2, slack_slots=48) == 48
    assert select_optimal_slot(traj, duration_slots=24, slack_slots=48) == 48

    df = _make_synthetic_test_predictions(periods=120)
    for dur_h in (1, 12):
        for slk_h in (0, 24):
            res = choose_policy_slots_for_arrivals(
                df, duration_hours=dur_h, slack_hours=slk_h
            )
            if slk_h == 0:
                for pol_slots in res["slots"].values():
                    assert np.all(pol_slots == 0)

    processed_path, models_dir = _create_synthetic_advisor_env(tmp_path)
    monkeypatch.setattr(carbon_advisor, "PROCESSED_PARQUET_PATH", processed_path)
    monkeypatch.setattr(carbon_advisor, "MODELS_DIR", models_dir)

    for dur_h in (1, 12):
        for slk_h in (0, 24):
            rec = carbon_advisor.recommend_schedule_offline(
                duration_hours=dur_h,
                slack_hours=slk_h,
                power_watts=250.0,
                at_utc="2025-01-12T12:00Z",
                processed_path=processed_path,
                models_dir=models_dir,
            )
            assert rec["duration_hours"] == dur_h
            assert rec["slack_hours"] == slk_h
            if slk_h == 0:
                assert rec["delay_hours"] == 0.0
                assert rec["estimated_co2_saved_grams"] == 0.0

            rc = carbon_advisor.main(
                [
                    "--mode",
                    "offline",
                    "--duration",
                    str(dur_h),
                    "--slack",
                    str(slk_h),
                    "--at",
                    "2025-01-12T12:00Z",
                    "--json",
                ]
            )
            assert rc == 0
            cli_out = json.loads(capsys.readouterr().out)
            assert cli_out["duration_hours"] == dur_h
            assert cli_out["slack_hours"] == slk_h
            if slk_h == 0:
                assert cli_out["delay_hours"] == 0.0
                assert cli_out["estimated_co2_saved_grams"] == 0.0


def test_schedule_bounds_rejects_invalid_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify out-of-range, negative, boolean, non-integer, and non-finite inputs fail."""
    invalid_durations: tuple[Any, ...] = (
        0,
        -1,
        13,
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        1.5,
        "2",
        None,
    )
    invalid_slacks: tuple[Any, ...] = (
        -1,
        25,
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        0.5,
        "4",
        None,
    )
    invalid_powers: tuple[Any, ...] = (
        0.0,
        -10.0,
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        "100",
        None,
    )

    for bad_dur in invalid_durations:
        with pytest.raises(ValueError):
            validate_duration_and_slack_hours(bad_dur, 12)
        with pytest.raises(ValueError):
            carbon_advisor.validate_schedule_inputs(bad_dur, 12, 250.0)

    for bad_slk in invalid_slacks:
        with pytest.raises(ValueError):
            validate_duration_and_slack_hours(2, bad_slk)
        with pytest.raises(ValueError):
            carbon_advisor.validate_schedule_inputs(2, bad_slk, 250.0)

    for bad_pwr in invalid_powers:
        with pytest.raises(ValueError):
            carbon_advisor.validate_schedule_inputs(2, 12, bad_pwr)

    traj = np.full(80, 150.0, dtype=np.float64)
    for bad_dur_slots in (0, 1, -2, 25, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            select_optimal_slot(traj, bad_dur_slots, 4)  # type: ignore[arg-type]
    for bad_slk_slots in (-1, 49, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            select_optimal_slot(traj, 4, bad_slk_slots)  # type: ignore[arg-type]

    for bad_val in (np.nan, np.inf, -np.inf):
        bad_traj = traj.copy()
        bad_traj[2] = bad_val
        with pytest.raises(ValueError, match="finite"):
            select_optimal_slot(bad_traj, 4, 4)

    df = _make_synthetic_test_predictions(periods=120)
    for bad_dur in (0, -1, 13, True, False, float("nan")):
        with pytest.raises(ValueError):
            choose_policy_slots_for_arrivals(df, bad_dur, 12)  # type: ignore[arg-type]
    for bad_slk in (-1, 25, True, False, float("inf")):
        with pytest.raises(ValueError):
            choose_policy_slots_for_arrivals(df, 2, bad_slk)  # type: ignore[arg-type]

    processed_path, models_dir = _create_synthetic_advisor_env(tmp_path)
    monkeypatch.setattr(carbon_advisor, "PROCESSED_PARQUET_PATH", processed_path)
    monkeypatch.setattr(carbon_advisor, "MODELS_DIR", models_dir)

    with pytest.raises(ValueError):
        carbon_advisor.recommend_schedule_offline(
            duration_hours=True,  # type: ignore[arg-type]
            slack_hours=12,
            power_watts=250.0,
            processed_path=processed_path,
            models_dir=models_dir,
        )
    with pytest.raises(ValueError):
        carbon_advisor.recommend_schedule_offline(
            duration_hours=2,
            slack_hours=25,
            power_watts=250.0,
            processed_path=processed_path,
            models_dir=models_dir,
        )
    with pytest.raises(ValueError):
        carbon_advisor.recommend_schedule_offline(
            duration_hours=2,
            slack_hours=12,
            power_watts=float("nan"),
            processed_path=processed_path,
            models_dir=models_dir,
        )

    for bad_argv in (
        ["--mode", "offline", "--duration", "0", "--slack", "12"],
        ["--mode", "offline", "--duration", "13", "--slack", "12"],
        ["--mode", "offline", "--duration", "2", "--slack", "-1"],
        ["--mode", "offline", "--duration", "2", "--slack", "25"],
        ["--mode", "offline", "--duration", "2", "--slack", "12", "--power-watts", "0"],
        ["--mode", "offline", "--duration", "2", "--slack", "12", "--power-watts", "nan"],
        ["--mode", "offline", "--duration", "2", "--slack", "12", "--power-watts", "inf"],
    ):
        with pytest.raises(ValueError):
            carbon_advisor.main(bad_argv)
