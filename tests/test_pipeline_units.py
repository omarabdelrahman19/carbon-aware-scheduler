"""Offline unit tests for Phase 1 ingestion, preprocessing, and gap auditing."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from research_core.config import (
    ACTUAL_COL,
    ALLOWED_API_BASE_URL,
    CAUSAL_INPUT_COL,
    DATA_END_UTC,
    DATA_START_UTC,
    OFFICIAL_FORECAST_REF_COL,
    TIMESTAMP_COL,
)
from research_core.data.fetch_carbon import (
    build_chunk_ranges,
    fetch_json_bounded,
    parse_api_records,
    validate_allowlisted_url,
)
from research_core.data.preprocess import (
    preprocess_carbon_data,
    save_phase1_artifacts,
)


class _FakeResponse:
    """Minimal mock HTTP response supporting streaming iter_content."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        chunks: list[bytes] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._chunks = chunks or [b'{"data": []}']
        self.headers = headers or {}
        self.closed = False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 16384):
        del chunk_size
        yield from self._chunks

    def close(self) -> None:
        self.closed = True


class _FakeSession:
    """Minimal mock requests.Session returning a preconfigured response."""

    def __init__(self, response: _FakeResponse) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self._response


def test_build_chunk_ranges_24_months() -> None:
    """Verify exact contiguous 14-day chunking across 2024-01-01 to 2026-01-01."""
    chunks = build_chunk_ranges(DATA_START_UTC, DATA_END_UTC, chunk_days=14)
    assert len(chunks) == 53
    assert chunks[0][0].strftime("%Y-%m-%dT%H:%MZ") == DATA_START_UTC
    assert chunks[-1][1].strftime("%Y-%m-%dT%H:%MZ") == DATA_END_UTC
    for idx, (c_start, c_end) in enumerate(chunks):
        span = c_end - c_start
        assert pd.Timedelta(0) < span <= pd.Timedelta(days=14)
        if idx > 0:
            assert chunks[idx - 1][1] == c_start


def test_validate_allowlisted_url_rejects_non_allowlisted() -> None:
    """Verify allowlisted HTTPS URL passes and non-allowlisted URLs fail."""
    ok_url = f"{ALLOWED_API_BASE_URL}intensity/2024-01-01T00:00Z/2024-01-15T00:00Z"
    assert validate_allowlisted_url(ok_url) == ok_url

    with pytest.raises(ValueError, match="allowlist"):
        validate_allowlisted_url("http://api.carbonintensity.org.uk/intensity")

    with pytest.raises(ValueError, match="allowlist"):
        validate_allowlisted_url("https://example.com/intensity")


def test_fetch_json_bounded_enforces_max_payload_bytes() -> None:
    """Verify streaming byte cap aborts oversized payloads before JSON decoding."""
    oversized_response = _FakeResponse(
        status_code=200,
        chunks=[b"a" * 600, b"b" * 600],
    )
    session = _FakeSession(oversized_response)
    url = f"{ALLOWED_API_BASE_URL}intensity/2024-01-01T00:00Z/2024-01-02T00:00Z"

    with pytest.raises(ValueError, match="max_bytes"):
        fetch_json_bounded(session, url, max_bytes=1024, max_retries=0)  # type: ignore[arg-type]

    assert oversized_response.closed is True
    assert session.calls[0]["verify"] is True
    assert session.calls[0]["allow_redirects"] is False


def test_preprocess_never_falls_back_to_official_forecast() -> None:
    """Verify null actuals stay NaN and never fall back to intensity.forecast."""
    payload = {
        "data": [
            {
                "from": "2024-01-01T00:00Z",
                "to": "2024-01-01T00:30Z",
                "intensity": {"forecast": 160, "actual": 155, "index": "moderate"},
            },
            {
                "from": "2024-01-01T00:30Z",
                "to": "2024-01-01T01:00Z",
                "intensity": {"forecast": 180, "actual": None, "index": "moderate"},
            },
        ]
    }
    raw_df = parse_api_records(payload)
    processed_df, gap_audit = preprocess_carbon_data(
        raw_df,
        start_utc="2024-01-01T00:00Z",
        end_utc="2024-01-01T01:00Z",
    )

    assert len(processed_df) == 2
    assert processed_df.loc[0, ACTUAL_COL] == 155.0
    assert pd.isna(processed_df.loc[1, ACTUAL_COL])
    assert processed_df.loc[1, OFFICIAL_FORECAST_REF_COL] == 180.0
    assert gap_audit["raw_null_actual_count"] == 1
    assert gap_audit["missing_timestamp_count"] == 0


def test_gap_audit_exact_counts_and_lengths() -> None:
    """Verify exact missing %, gap count, max gap length, and histogram."""
    # 10 slots from 00:00 to 05:00:
    # slot 0: actual=100
    # slot 1: actual=None (null actual, length 1)
    # slot 2, 3, 4: observed
    # slot 5, 6, 7: missing timestamps (length 3)
    # slot 8, 9: observed
    records = []
    for idx in range(10):
        if idx in {5, 6, 7}:
            continue
        t_from = (pd.Timestamp("2024-01-01T00:00Z") + pd.Timedelta(minutes=30 * idx)).strftime(
            "%Y-%m-%dT%H:%MZ"
        )
        t_to = (
            pd.Timestamp("2024-01-01T00:00Z") + pd.Timedelta(minutes=30 * (idx + 1))
        ).strftime("%Y-%m-%dT%H:%MZ")
        records.append(
            {
                "from": t_from,
                "to": t_to,
                "intensity": {
                    "forecast": 150 + idx,
                    "actual": None if idx == 1 else float(100 + idx),
                    "index": "low",
                },
            }
        )

    raw_df = parse_api_records({"data": records})
    _, gap_audit = preprocess_carbon_data(
        raw_df,
        start_utc="2024-01-01T00:00Z",
        end_utc="2024-01-01T05:00Z",
    )

    assert gap_audit["total_expected_slots"] == 10
    assert gap_audit["observed_actual_count"] == 6
    assert gap_audit["missing_actual_count"] == 4
    assert gap_audit["missing_actual_pct"] == 40.0
    assert gap_audit["raw_null_actual_count"] == 1
    assert gap_audit["missing_timestamp_count"] == 3
    assert gap_audit["gap_count"] == 2
    assert gap_audit["max_gap_slots"] == 3
    assert gap_audit["max_gap_hours"] == 1.5
    assert gap_audit["gap_length_histogram"] == {
        "1": 1,
        "2": 0,
        "3_to_6": 1,
        "gt_6": 0,
    }


def test_causal_gap_handling_zero_future_leakage() -> None:
    """Mutating observations after a gap must never alter values at or before gap end."""
    base_times = pd.date_range(
        "2024-01-01T00:00Z", "2024-01-01T04:00Z", freq="30min", inclusive="left", tz="UTC"
    )
    # Gap at indices 2, 3, 4 (3 slots; causal ffill limit=2 fills 2 & 3, leaves 4 NaN)
    actual_a = [100.0, 120.0, np.nan, np.nan, np.nan, 200.0, 210.0, 220.0]
    actual_b = [100.0, 120.0, np.nan, np.nan, np.nan, 99999.0, 88888.0, 77777.0]

    def _make_raw(values: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                TIMESTAMP_COL: base_times,
                "timestamp_to_utc": base_times + pd.Timedelta(minutes=30),
                ACTUAL_COL: values,
                OFFICIAL_FORECAST_REF_COL: [150.0] * len(values),
                "intensity_index": ["moderate"] * len(values),
            }
        )

    proc_a, _ = preprocess_carbon_data(
        _make_raw(actual_a),
        start_utc="2024-01-01T00:00Z",
        end_utc="2024-01-01T04:00Z",
        max_causal_ffill_steps=2,
    )
    proc_b, _ = preprocess_carbon_data(
        _make_raw(actual_b),
        start_utc="2024-01-01T00:00Z",
        end_utc="2024-01-01T04:00Z",
        max_causal_ffill_steps=2,
    )

    cols_to_check = [
        ACTUAL_COL,
        CAUSAL_INPUT_COL,
        "is_actual_missing",
        "is_causal_imputed",
        "steps_since_last_actual",
    ]
    pd.testing.assert_frame_equal(
        proc_a.loc[:4, cols_to_check],
        proc_b.loc[:4, cols_to_check],
    )
    assert proc_a.loc[2, CAUSAL_INPUT_COL] == 120.0
    assert proc_a.loc[3, CAUSAL_INPUT_COL] == 120.0
    assert pd.isna(proc_a.loc[4, CAUSAL_INPUT_COL])
    assert proc_a.loc[4, "steps_since_last_actual"] == 3.0


def test_manifest_sha256_matches_processed_parquet(tmp_path: Path) -> None:
    """Verify saved fetch_manifest.json records exact SHA-256 of processed Parquet."""
    payload = {
        "data": [
            {
                "from": "2024-01-01T00:00Z",
                "to": "2024-01-01T00:30Z",
                "intensity": {"forecast": 140, "actual": 135, "index": "low"},
            },
            {
                "from": "2024-01-01T00:30Z",
                "to": "2024-01-01T01:00Z",
                "intensity": {"forecast": 145, "actual": 142, "index": "low"},
            },
        ]
    }
    raw_df = parse_api_records(payload)
    processed_df, gap_audit = preprocess_carbon_data(
        raw_df,
        start_utc="2024-01-01T00:00Z",
        end_utc="2024-01-01T01:00Z",
    )

    processed_path = tmp_path / "processed.parquet"
    gap_audit_path = tmp_path / "gap_audit.json"
    manifest_path = tmp_path / "fetch_manifest.json"

    fetch_stats = {
        "window_start_utc": "2024-01-01T00:00Z",
        "window_end_utc": "2024-01-01T01:00Z",
        "chunk_days": 14,
        "chunk_count": 1,
        "chunks_fetched_from_network": 0,
        "chunks_loaded_from_cache": 1,
        "raw_row_count": len(raw_df),
    }

    manifest = save_phase1_artifacts(
        processed_df,
        gap_audit,
        fetch_stats,
        processed_path=processed_path,
        gap_audit_path=gap_audit_path,
        manifest_path=manifest_path,
    )

    expected_sha256 = hashlib.sha256(processed_path.read_bytes()).hexdigest()
    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["processed_parquet_sha256"] == expected_sha256
    assert saved_manifest["processed_parquet_sha256"] == expected_sha256
    assert saved_manifest["processed_row_count"] == 2
