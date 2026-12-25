"""Automated zero-data-leakage and purged chronological split tests."""

import numpy as np
import pandas as pd
import pytest

from research_core.config import (
    ACTUAL_COL,
    CAUSAL_INPUT_COL,
    DATA_END_UTC,
    DATA_START_UTC,
    EXOGENOUS_FORBIDDEN_FEATURE_COLS,
    HORIZONS_HOURS,
    HORIZON_STEPS,
    OFFICIAL_FORECAST_REF_COL,
    PROCESSED_PARQUET_PATH,
    TIMESTAMP_COL,
    WARMUP_END_UTC,
    YEAR1_VAL_END_UTC,
)
from research_core.data.fetch_carbon import parse_utc_timestamp
from research_core.data.preprocess import preprocess_carbon_data
from research_core.features.causal_features import (
    ALL_FEATURE_COLUMNS,
    FEATURE_GROUPS,
    build_causal_features_and_targets,
    get_all_split_specs,
    get_feature_columns,
    slice_purged_split,
)
from research_core.simulation.scheduler import choose_policy_slots_for_arrivals


def _make_synthetic_processed(
    start_utc: str = "2024-01-01T00:00Z",
    periods: int = 960,
    gap_slice: slice | None = None,
) -> pd.DataFrame:
    """Create a synthetic uniform 30-min processed DataFrame for offline tests."""
    ts = pd.date_range(start_utc, periods=periods, freq="30min", tz="UTC")
    idx = np.arange(periods, dtype=np.float64)
    actual = 180.0 + 40.0 * np.sin(2.0 * np.pi * idx / 48.0) + 0.05 * idx
    forecast_ref = actual + 5.0

    if gap_slice is not None:
        actual[gap_slice] = np.nan

    raw_df = pd.DataFrame(
        {
            TIMESTAMP_COL: ts,
            "timestamp_to_utc": ts + pd.Timedelta(minutes=30),
            ACTUAL_COL: actual,
            OFFICIAL_FORECAST_REF_COL: forecast_ref,
            "intensity_index": ["moderate"] * periods,
        }
    )
    end_utc = (ts[-1] + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ")
    processed_df, _ = preprocess_carbon_data(
        raw_df,
        start_utc=start_utc,
        end_utc=end_utc,
    )
    return processed_df


def test_future_perturbation_invariance() -> None:
    """Corrupting rows after t_cut must leave all features at t <= t_cut bit-identical."""
    gap = slice(420, 424)
    base_proc = _make_synthetic_processed(periods=960, gap_slice=gap)
    base_feat = build_causal_features_and_targets(base_proc)

    feature_cols = list(ALL_FEATURE_COLUMNS)
    # Test cutoffs before the gap, inside the gap, and after the gap
    for cut_idx in (418, 421, 500):
        perturbed_proc = base_proc.copy(deep=True)
        perturbed_proc.loc[cut_idx + 1 :, ACTUAL_COL] = 99999.0
        perturbed_proc.loc[cut_idx + 1 :, CAUSAL_INPUT_COL] = 99999.0
        perturbed_proc.loc[cut_idx + 1 :, OFFICIAL_FORECAST_REF_COL] = 99999.0

        perturbed_feat = build_causal_features_and_targets(perturbed_proc)
        pd.testing.assert_frame_equal(
            base_feat.loc[:cut_idx, feature_cols],
            perturbed_feat.loc[:cut_idx, feature_cols],
            check_exact=True,
        )


def test_exogenous_forecast_ref_excluded_and_invariant() -> None:
    """Ensure grid_official_forecast_ref and targets are never in feature matrices."""
    forbidden = {
        *EXOGENOUS_FORBIDDEN_FEATURE_COLS,
        ACTUAL_COL,
        CAUSAL_INPUT_COL,
        TIMESTAMP_COL,
        "timestamp_to_utc",
        *[f"target_{h}h" for h in HORIZONS_HOURS],
        *[f"target_ts_{h}h" for h in HORIZONS_HOURS],
    }
    assert forbidden.isdisjoint(set(ALL_FEATURE_COLUMNS))
    for group_name, cols in FEATURE_GROUPS.items():
        assert forbidden.isdisjoint(set(cols)), f"Forbidden column in group '{group_name}'"

    base_proc = _make_synthetic_processed(periods=600)
    mutated_proc = base_proc.copy(deep=True)
    mutated_proc[OFFICIAL_FORECAST_REF_COL] = 77777.0

    base_feat = build_causal_features_and_targets(base_proc)
    mutated_feat = build_causal_features_and_targets(mutated_proc)

    feature_cols = list(ALL_FEATURE_COLUMNS)
    pd.testing.assert_frame_equal(
        base_feat[feature_cols],
        mutated_feat[feature_cols],
        check_exact=True,
    )


def test_target_purity_no_imputation() -> None:
    """Targets must equal raw actual_gco2_kwh shifted by -2*h, never causal_input."""
    # 2-slot gap at indices 500..501 is filled in actual_causal_input, but must stay NaN in actual_gco2_kwh
    proc_df = _make_synthetic_processed(periods=600, gap_slice=slice(500, 502))
    assert proc_df.loc[500, CAUSAL_INPUT_COL] > 0.0
    assert pd.isna(proc_df.loc[500, ACTUAL_COL])

    feat_df = build_causal_features_and_targets(proc_df)
    for horizon_h in HORIZONS_HOURS:
        steps = HORIZON_STEPS[horizon_h]
        expected_target = proc_df[ACTUAL_COL].shift(-steps)
        pd.testing.assert_series_equal(
            feat_df[f"target_{horizon_h}h"],
            expected_target,
            check_names=False,
            check_exact=True,
        )
        expected_target_ts = feat_df[TIMESTAMP_COL] + pd.Timedelta(hours=horizon_h)
        pd.testing.assert_series_equal(
            feat_df[f"target_ts_{horizon_h}h"],
            expected_target_ts,
            check_names=False,
            check_exact=True,
        )
        # Specifically confirm the gap slot stays NaN as a target (zero imputation)
        assert pd.isna(feat_df.loc[500 - steps, f"target_{horizon_h}h"])


def test_purged_split_boundaries_all_folds_and_horizons() -> None:
    """Verify strict chronological purged split boundaries across all folds and horizons."""
    if PROCESSED_PARQUET_PATH.exists():
        proc_df = pd.read_parquet(PROCESSED_PARQUET_PATH)
    else:
        proc_df = _make_synthetic_processed(start_utc=DATA_START_UTC, periods=35088)

    feat_df = build_causal_features_and_targets(proc_df)
    warmup_end = pd.Timestamp(parse_utc_timestamp(WARMUP_END_UTC))

    for split in get_all_split_specs():
        for horizon_h in HORIZONS_HOURS:
            sliced = slice_purged_split(feat_df, split, horizon_h, drop_na_targets=True)
            train_df = sliced["train"]
            val_df = sliced["val"]
            test_df = sliced["test"]

            target_col = f"target_{horizon_h}h"
            target_ts_col = f"target_ts_{horizon_h}h"

            assert not train_df.empty
            assert not val_df.empty
            assert train_df[target_col].isna().sum() == 0
            assert val_df[target_col].isna().sum() == 0

            assert train_df[TIMESTAMP_COL].min() >= warmup_end
            assert train_df[TIMESTAMP_COL].max() < val_df[TIMESTAMP_COL].min()
            assert train_df[target_ts_col].max() < val_df[TIMESTAMP_COL].min()

            train_ts_set = set(train_df[TIMESTAMP_COL])
            val_ts_set = set(val_df[TIMESTAMP_COL])
            assert train_ts_set.isdisjoint(val_ts_set)

            if split.test_start_utc is not None:
                assert not test_df.empty
                assert test_df[target_col].isna().sum() == 0
                assert val_df[TIMESTAMP_COL].max() < test_df[TIMESTAMP_COL].min()
                assert val_df[target_ts_col].max() < test_df[TIMESTAMP_COL].min()
                test_ts_set = set(test_df[TIMESTAMP_COL])
                assert train_ts_set.isdisjoint(test_ts_set)
                assert val_ts_set.isdisjoint(test_ts_set)
            else:
                assert test_df.empty


def test_feature_groups_disjoint_and_ablation_selector() -> None:
    """Verify exact named feature groups for Phase 3 ablation and clean exclusion."""
    expected_groups = {
        "cyclical_time",
        "past_lags",
        "causal_rolling",
        "first_order_deltas",
        "imputation_flags",
    }
    assert set(FEATURE_GROUPS.keys()) == expected_groups

    seen: set[str] = set()
    for group_name, cols in FEATURE_GROUPS.items():
        assert len(cols) > 0, f"Group '{group_name}' must be non-empty"
        overlap = seen.intersection(cols)
        assert not overlap, f"Duplicate features across groups: {overlap}"
        seen.update(cols)

    assert len(ALL_FEATURE_COLUMNS) == len(seen)

    for group_name, cols in FEATURE_GROUPS.items():
        subset = get_feature_columns(exclude_groups=[group_name])
        assert set(subset) == seen - set(cols)

    with pytest.raises(ValueError, match="Unknown feature group"):
        get_feature_columns(exclude_groups=["nonexistent_group"])


def test_real_processed_data_val_and_year2_zero_missing_actuals() -> None:
    """On real Phase 1 data, verify Year 1 Val and Year 2 Test have 0 missing actuals."""
    if not PROCESSED_PARQUET_PATH.exists():
        pytest.skip("Processed Parquet not generated yet")

    proc_df = pd.read_parquet(PROCESSED_PARQUET_PATH)
    val_start = pd.Timestamp(parse_utc_timestamp("2024-11-01T00:00Z"))
    year2_start = pd.Timestamp(parse_utc_timestamp(YEAR1_VAL_END_UTC))
    data_end = pd.Timestamp(parse_utc_timestamp(DATA_END_UTC))

    val_and_test = proc_df[
        (proc_df[TIMESTAMP_COL] >= val_start) & (proc_df[TIMESTAMP_COL] < data_end)
    ]
    assert int(val_and_test[ACTUAL_COL].isna().sum()) == 0

    year2 = proc_df[
        (proc_df[TIMESTAMP_COL] >= year2_start) & (proc_df[TIMESTAMP_COL] < data_end)
    ]
    assert len(year2) == 17520
    assert int(year2[ACTUAL_COL].isna().sum()) == 0


def test_simulator_causality_invariance() -> None:
    """Mutating ground truth after t_0 must never alter causal policies' selected slots."""
    periods = 120
    ts = pd.date_range("2025-02-01T00:00Z", periods=periods, freq="30min", tz="UTC")
    idx = np.arange(periods, dtype=np.float64)
    actual = 180.0 + 30.0 * np.sin(2.0 * np.pi * idx / 48.0)

    df_base = pd.DataFrame(
        {
            TIMESTAMP_COL: ts,
            "fold": ["Q1_Winter"] * periods,
            ACTUAL_COL: actual,
        }
    )
    for h in HORIZONS_HOURS:
        df_base[f"lgbm_{h}h"] = 175.0 - 15.0 * np.sin(2.0 * np.pi * (idx + h * 2) / 48.0)
        df_base[f"seasonal_naive_24h_{h}h"] = 180.0 + 25.0 * np.cos(
            2.0 * np.pi * (idx + h * 2) / 48.0
        )

    df_mutated = df_base.copy(deep=True)
    # Corrupt every future ground-truth slot strictly after arrival i=0
    df_mutated.loc[1:, ACTUAL_COL] = 99999.0
    df_mutated.loc[18:22, ACTUAL_COL] = 1.0

    res_base = choose_policy_slots_for_arrivals(df_base, duration_hours=2, slack_hours=12)
    res_mut = choose_policy_slots_for_arrivals(df_mutated, duration_hours=2, slack_hours=12)

    for causal_policy in ("immediate", "baseline_forecast", "lightgbm_forecast"):
        assert int(res_base["slots"][causal_policy][0]) == int(
            res_mut["slots"][causal_policy][0]
        )

    # Oracle uses hindsight ground truth so it shifts to the injected 1.0 window at slot 18
    assert int(res_mut["slots"]["oracle"][0]) == 18
