"""Central configuration and security allowlist constants for research_core."""

from pathlib import Path
from typing import Any, Final

# Workspace-relative paths
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Final[Path] = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Final[Path] = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models_artifacts"
PAPER_ARTIFACTS_DIR: Final[Path] = PROJECT_ROOT / "paper_artifacts"
DASHBOARD_ARTIFACTS_DIR: Final[Path] = (
    PROJECT_ROOT / "dashboard" / "src" / "data" / "artifacts"
)

# Phase 1 artifact paths
RAW_PARQUET_PATH: Final[Path] = DATA_RAW_DIR / "carbon_intensity_raw.parquet"
FETCH_MANIFEST_PATH: Final[Path] = DATA_RAW_DIR / "fetch_manifest.json"
PROCESSED_PARQUET_PATH: Final[Path] = (
    DATA_PROCESSED_DIR / "carbon_intensity_processed.parquet"
)
GAP_AUDIT_PATH: Final[Path] = DATA_PROCESSED_DIR / "gap_audit.json"

# Phase 2 artifact paths
FEATURES_PARQUET_PATH: Final[Path] = (
    DATA_PROCESSED_DIR / "features_and_targets.parquet"
)
SPLIT_MANIFEST_PATH: Final[Path] = DATA_PROCESSED_DIR / "split_manifest.json"

# Phase 3 artifact paths
TEST_PREDICTIONS_PARQUET_PATH: Final[Path] = (
    DATA_PROCESSED_DIR / "test_predictions.parquet"
)

# Strict network egress allowlist (read-only HTTPS GET only)
ALLOWED_API_BASE_URL: Final[str] = "https://api.carbonintensity.org.uk/"
ALLOWED_URL_PREFIXES: Final[tuple[str, ...]] = (ALLOWED_API_BASE_URL,)
HTTP_TIMEOUT: Final[tuple[int, int]] = (5, 15)
HTTP_MAX_RETRIES: Final[int] = 3
HTTP_BACKOFF_BASE_SECONDS: Final[float] = 1.0
HTTP_MAX_PAYLOAD_BYTES: Final[int] = 2 * 1024 * 1024
API_CHUNK_DAYS: Final[int] = 14

# Deterministic 24-month UTC window (2024 leap year 366d + 2025 365d = 731 days)
DATA_START_UTC: Final[str] = "2024-01-01T00:00Z"
DATA_END_UTC: Final[str] = "2026-01-01T00:00Z"
INTERVAL_MINUTES: Final[int] = 30
HISTORY_DAYS: Final[int] = 731

# Canonical column names & leakage boundaries
TIMESTAMP_COL: Final[str] = "timestamp_utc"
ACTUAL_COL: Final[str] = "actual_gco2_kwh"
CAUSAL_INPUT_COL: Final[str] = "actual_causal_input"
OFFICIAL_FORECAST_REF_COL: Final[str] = "grid_official_forecast_ref"
EXOGENOUS_FORBIDDEN_FEATURE_COLS: Final[tuple[str, ...]] = (OFFICIAL_FORECAST_REF_COL,)

# Time-series & ML pipeline configuration
HORIZONS_HOURS: Final[tuple[int, ...]] = (1, 3, 6, 12, 24)
HORIZON_STEPS: Final[dict[int, int]] = {h: h * 2 for h in HORIZONS_HOURS}
MAX_CAUSAL_FFILL_STEPS: Final[int] = 2

# Phases 2-4 publication-grade evaluation roadmap constants
WARMUP_HOURS: Final[int] = 168
WARMUP_STEPS: Final[int] = 336
WARMUP_END_UTC: Final[str] = "2024-01-08T00:00Z"
SEASONAL_VAL_DAYS: Final[int] = 60
YEAR1_TRAIN_END_UTC: Final[str] = "2024-11-01T00:00Z"
YEAR1_VAL_END_UTC: Final[str] = "2025-01-01T00:00Z"
SEASONAL_FOLDS: Final[tuple[dict[str, str], ...]] = (
    {
        "name": "Q1_Winter",
        "start_utc": "2025-01-01T00:00Z",
        "end_utc": "2025-04-01T00:00Z",
    },
    {
        "name": "Q2_Spring",
        "start_utc": "2025-04-01T00:00Z",
        "end_utc": "2025-07-01T00:00Z",
    },
    {
        "name": "Q3_Summer",
        "start_utc": "2025-07-01T00:00Z",
        "end_utc": "2025-10-01T00:00Z",
    },
    {
        "name": "Q4_Autumn",
        "start_utc": "2025-10-01T00:00Z",
        "end_utc": "2026-01-01T00:00Z",
    },
)
BOOTSTRAP_BLOCK_SIZE: Final[int] = 48
BOOTSTRAP_SAMPLES: Final[int] = 1000
BOOTSTRAP_CONFIDENCE_LEVEL: Final[float] = 0.95

# Scheduling simulator configuration
SIM_DURATIONS_HOURS: Final[tuple[int, ...]] = (1, 2, 4)
SIM_SLACK_HOURS: Final[tuple[int, ...]] = (2, 6, 12, 24)
RANDOM_SEED: Final[int] = 42
SIMULATION_ARTIFACT_PATH: Final[Path] = DASHBOARD_ARTIFACTS_DIR / "simulation.json"
WORKLOAD_PRESETS: Final[dict[str, dict[str, Any]]] = {
    "ml-training": {
        "label": "ML Model Training",
        "duration_hours": 4,
        "slack_hours": 12,
        "power_watts": 350.0,
        "description": "Single-GPU training or hyperparameter sweep batch job.",
    },
    "ci-build": {
        "label": "Heavy CI / Docker Build",
        "duration_hours": 1,
        "slack_hours": 6,
        "power_watts": 150.0,
        "description": "Nightly integration test matrix and container image build.",
    },
    "etl-batch": {
        "label": "Warehouse ETL Compaction",
        "duration_hours": 2,
        "slack_hours": 12,
        "power_watts": 250.0,
        "description": "Parquet compaction, embeddings backfill, or analytics rollup.",
    },
    "video-transcode": {
        "label": "Media Transcoding Batch",
        "duration_hours": 2,
        "slack_hours": 24,
        "power_watts": 400.0,
        "description": "Multi-stream video encoding or 3D asset rendering queue.",
    },
}

# Phase 3 deterministic LightGBM & Carbon ROI constants
CPU_TDP_WATTS_UPPER_BOUND: Final[float] = 65.0
LGBM_NUM_BOOST_ROUND: Final[int] = 1000
LGBM_EARLY_STOPPING_ROUNDS: Final[int] = 50
LGBM_PARAMS: Final[dict[str, Any]] = {
    "objective": "regression",
    "metric": ["l1", "l2"],
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "num_threads": 4,
    "seed": RANDOM_SEED,
    "feature_fraction_seed": RANDOM_SEED,
    "bagging_seed": RANDOM_SEED,
    "data_random_seed": RANDOM_SEED,
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}
