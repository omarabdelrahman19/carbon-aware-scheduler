"""Deterministic CLI entrypoint for research_core pipeline phases."""

import argparse
from typing import Sequence

import pandas as pd

from research_core.config import (
    FEATURES_PARQUET_PATH,
    PROCESSED_PARQUET_PATH,
    TEST_PREDICTIONS_PARQUET_PATH,
)
from research_core.data.fetch_carbon import fetch_carbon_history
from research_core.data.preprocess import preprocess_carbon_data, save_phase1_artifacts
from research_core.features.causal_features import (
    FEATURE_GROUPS,
    build_causal_features_and_targets,
    build_split_manifest,
    save_phase2_artifacts,
)
from research_core.models.evaluate import (
    build_forecast_showcase,
    compute_carbon_roi,
    evaluate_predictions,
    export_dashboard_phase3_artifacts,
    export_paper_tables,
    run_feature_ablation,
)
from research_core.models.train_lgbm import train_all_seasonal_models
from research_core.simulation.scheduler import (
    export_simulation_dashboard_artifact,
    export_simulation_paper_tables,
    run_full_simulation,
)


def run_phase_1(*, force_fetch: bool = False) -> None:
    """Execute Phase 1: chunked HTTPS fetch, causal preprocessing, and gap audit."""
    raw_df, fetch_stats = fetch_carbon_history(force=force_fetch)
    processed_df, gap_audit = preprocess_carbon_data(raw_df)
    manifest = save_phase1_artifacts(processed_df, gap_audit, fetch_stats)

    print(
        f"Phase 1 complete | chunks={manifest['chunk_count']} "
        f"(network={manifest['chunks_fetched_from_network']}, "
        f"cache={manifest['chunks_loaded_from_cache']}) | "
        f"raw_rows={manifest['raw_row_count']} | "
        f"processed_rows={manifest['processed_row_count']} | "
        f"missing_actual={gap_audit['missing_actual_count']} "
        f"({gap_audit['missing_actual_pct']}%) | "
        f"gaps={gap_audit['gap_count']} (max={gap_audit['max_gap_slots']} slots) | "
        f"sha256={manifest['processed_parquet_sha256']}"
    )


def run_phase_2() -> None:
    """Execute Phase 2: causal feature engineering, pure targets, and purged splits."""
    if not PROCESSED_PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{PROCESSED_PARQUET_PATH}'. Run --phase 1 first."
        )
    processed_df = pd.read_parquet(PROCESSED_PARQUET_PATH)
    features_df = build_causal_features_and_targets(processed_df)
    split_manifest = build_split_manifest(features_df)
    save_phase2_artifacts(features_df, split_manifest)

    split_names = ", ".join(split_manifest["splits"].keys())
    print(
        f"Phase 2 complete | rows={split_manifest['total_rows']} | "
        f"features={split_manifest['feature_count']} | "
        f"groups={len(FEATURE_GROUPS)} | "
        f"splits=[{split_names}]"
    )


def run_phase_3() -> None:
    """Execute Phase 3: multi-horizon LightGBM, baselines, ablation, bootstrap CIs, and exports."""
    if not FEATURES_PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Features dataset not found at '{FEATURES_PARQUET_PATH}'. Run --phase 2 first."
        )
    features_df = pd.read_parquet(FEATURES_PARQUET_PATH)
    test_predictions_df, training_telemetry = train_all_seasonal_models(features_df)
    TEST_PREDICTIONS_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    test_predictions_df.to_parquet(TEST_PREDICTIONS_PARQUET_PATH, index=False)

    eval_results = evaluate_predictions(test_predictions_df)
    ablation_results = run_feature_ablation(features_df, test_predictions_df)
    carbon_roi = compute_carbon_roi(training_telemetry, test_predictions_df)
    forecast_showcase = build_forecast_showcase(
        test_predictions_df, training_telemetry
    )

    export_paper_tables(eval_results, ablation_results, carbon_roi)
    export_dashboard_phase3_artifacts(
        eval_results,
        ablation_results,
        carbon_roi,
        forecast_showcase,
        training_telemetry,
    )

    mae_summary = ", ".join(
        f"{h}h={eval_results['overall'][f'{h}h']['lgbm']['mae']['value']:.2f}"
        for h in eval_results["horizons_hours"]
    )
    print(
        f"Phase 3 complete | models={training_telemetry['model_count']} | "
        f"test_rows={len(test_predictions_df)} | "
        f"lgbm_mae=({mae_summary}) | "
        f"train_s={carbon_roi['total_train_seconds']:.2f} | "
        f"co2_upper_g={carbon_roi['total_annual_ml_co2_grams_upper_bound']:.4f}"
    )


def run_phase_4() -> None:
    """Execute Phase 4: causal batch scheduling simulator, tail regret, and exports."""
    if not TEST_PREDICTIONS_PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Test predictions not found at '{TEST_PREDICTIONS_PARQUET_PATH}'. Run --phase 3 first."
        )
    test_predictions_df = pd.read_parquet(TEST_PREDICTIONS_PARQUET_PATH)
    sim_results = run_full_simulation(test_predictions_df)
    export_simulation_paper_tables(sim_results)
    sim_json_path = export_simulation_dashboard_artifact(sim_results)

    flagship = sim_results["overall_grid"]["d2h_s12h"]["policies"]["lightgbm_forecast"]
    print(
        f"Phase 4 complete | configs=12 | flagship(2h,12h)_lgbm: "
        f"co2_red={flagship['co2_reduction_pct']['value']:.2f}% | "
        f"capture={flagship['capture_ratio_pct']['value']:.2f}% | "
        f"avg_delay={flagship['avg_delay_hours']['value']:.2f}h | "
        f"p95_regret={flagship['p95_regret_gco2_kwh']['value']:.2f} | "
        f"sim_json_bytes={sim_json_path.stat().st_size}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Hardened Carbon-Aware LightGBM research pipeline."
    )
    parser.add_argument(
        "--phase",
        type=int,
        required=True,
        choices=[1, 2, 3, 4],
        help="Pipeline phase to execute (1-4).",
    )
    parser.add_argument(
        "--force-fetch",
        action="store_true",
        help="Bypass cached raw chunks during Phase 1 fetch.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.phase == 1:
        run_phase_1(force_fetch=args.force_fetch)
        return 0
    if args.phase == 2:
        run_phase_2()
        return 0
    if args.phase == 3:
        run_phase_3()
        return 0
    if args.phase == 4:
        run_phase_4()
        return 0

    raise NotImplementedError(f"Phase {args.phase} will be implemented in the next stage.")


if __name__ == "__main__":
    raise SystemExit(main())
