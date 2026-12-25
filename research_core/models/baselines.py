"""Strictly causal baseline forecasters and offline exogenous reference alignment."""

from typing import Final

import numpy as np
import pandas as pd

from research_core.config import (
    HORIZONS_HOURS,
    HORIZON_STEPS,
    OFFICIAL_FORECAST_REF_COL,
)

BASELINE_NAMES: Final[tuple[str, ...]] = (
    "persistence",
    "seasonal_naive_24h",
    "rolling_mean_24h",
)

BASELINE_NOTES: Final[dict[str, str]] = {
    "persistence": (
        "Strictly causal persistence y_hat(t + h | t) = actual_causal_input(t)."
    ),
    "seasonal_naive_24h": (
        "Strictly causal 24h seasonal naive y_hat(t + h | t) = actual_causal_input(t + h - 24h). "
        "Note: at h = 24h, t + 24h - 24h = t, so seasonal_naive_24h coincides identically with persistence."
    ),
    "rolling_mean_24h": (
        "Strictly causal 24h trailing rolling mean of actual_causal_input up to time t."
    ),
    "official_forecast_ref": (
        "Exogenous weather-informed National Grid ESO official forecast aligned to target slot t + h; "
        "evaluated offline as an external upper-reference benchmark only and never used as a model feature."
    ),
}


def compute_causal_baselines(features_df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal baseline forecasts for every horizon from lag_0 and roll_mean_24h."""
    required = ("lag_0", "roll_mean_24h")
    missing = [col for col in required if col not in features_df.columns]
    if missing:
        raise ValueError(f"Missing required baseline input column(s): {missing}")

    lag_0 = pd.to_numeric(features_df["lag_0"], errors="coerce").astype("float64")
    roll_mean_24h = pd.to_numeric(
        features_df["roll_mean_24h"], errors="coerce"
    ).astype("float64")

    columns: dict[str, np.ndarray] = {}
    for horizon_h in HORIZONS_HOURS:
        steps = HORIZON_STEPS[horizon_h]
        lag_offset = 48 - steps
        if lag_offset < 0:
            raise ValueError(
                f"Horizon {horizon_h}h exceeds 24h causal seasonal naive bound"
            )
        columns[f"persistence_{horizon_h}h"] = lag_0.to_numpy(dtype=np.float64)
        columns[f"seasonal_naive_24h_{horizon_h}h"] = (
            lag_0.shift(lag_offset).to_numpy(dtype=np.float64)
        )
        columns[f"rolling_mean_24h_{horizon_h}h"] = roll_mean_24h.to_numpy(
            dtype=np.float64
        )

    return pd.DataFrame(columns, index=features_df.index)


def align_official_forecast_ref(features_df: pd.DataFrame) -> pd.DataFrame:
    """Align exogenous National Grid ESO official forecast to target slot t + h (offline benchmark only)."""
    if OFFICIAL_FORECAST_REF_COL not in features_df.columns:
        columns = {
            f"official_forecast_ref_{h}h": np.full(
                len(features_df), np.nan, dtype=np.float64
            )
            for h in HORIZONS_HOURS
        }
        return pd.DataFrame(columns, index=features_df.index)

    official = pd.to_numeric(
        features_df[OFFICIAL_FORECAST_REF_COL], errors="coerce"
    ).astype("float64")
    columns = {
        f"official_forecast_ref_{horizon_h}h": (
            official.shift(-HORIZON_STEPS[horizon_h]).to_numpy(dtype=np.float64)
        )
        for horizon_h in HORIZONS_HOURS
    }
    return pd.DataFrame(columns, index=features_df.index)
