"""Hardened chunked HTTPS fetcher for UK National Grid Carbon Intensity API."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any

import pandas as pd
import requests

from research_core.config import (
    ACTUAL_COL,
    ALLOWED_API_BASE_URL,
    API_CHUNK_DAYS,
    DATA_END_UTC,
    DATA_RAW_DIR,
    DATA_START_UTC,
    HTTP_BACKOFF_BASE_SECONDS,
    HTTP_MAX_PAYLOAD_BYTES,
    HTTP_MAX_RETRIES,
    HTTP_TIMEOUT,
    OFFICIAL_FORECAST_REF_COL,
    TIMESTAMP_COL,
)

_API_UTC_FMT = "%Y-%m-%dT%H:%MZ"
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def parse_utc_timestamp(ts_str: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string ending in Z into a UTC datetime."""
    if not ts_str.endswith("Z"):
        raise ValueError(f"Expected UTC timestamp ending in 'Z', got '{ts_str}'")
    dt = datetime.fromisoformat(ts_str[:-1])
    return dt.replace(tzinfo=timezone.utc)


def format_api_utc(dt: datetime) -> str:
    """Format a UTC datetime for the Carbon Intensity API path."""
    return dt.astimezone(timezone.utc).strftime(_API_UTC_FMT)


def validate_allowlisted_url(url: str) -> str:
    """Enforce that outbound URLs strictly target the allowlisted HTTPS base."""
    if not isinstance(url, str) or not url.startswith(ALLOWED_API_BASE_URL):
        raise ValueError(
            f"Outbound URL rejected by egress allowlist: '{url}'. "
            f"Only '{ALLOWED_API_BASE_URL}' is permitted."
        )
    return url


def build_chunk_ranges(
    start_utc: str = DATA_START_UTC,
    end_utc: str = DATA_END_UTC,
    chunk_days: int = API_CHUNK_DAYS,
) -> list[tuple[datetime, datetime]]:
    """Split [start_utc, end_utc) into contiguous chunks of at most chunk_days days."""
    if chunk_days <= 0:
        raise ValueError("chunk_days must be positive")
    start_dt = parse_utc_timestamp(start_utc)
    end_dt = parse_utc_timestamp(end_utc)
    if start_dt >= end_dt:
        raise ValueError("start_utc must be strictly earlier than end_utc")

    chunks: list[tuple[datetime, datetime]] = []
    cursor = start_dt
    delta = timedelta(days=chunk_days)
    while cursor < end_dt:
        next_cursor = min(cursor + delta, end_dt)
        chunks.append((cursor, next_cursor))
        cursor = next_cursor
    return chunks


def fetch_json_bounded(
    session: requests.Session,
    url: str,
    *,
    timeout: tuple[int, int] = HTTP_TIMEOUT,
    max_bytes: int = HTTP_MAX_PAYLOAD_BYTES,
    max_retries: int = HTTP_MAX_RETRIES,
    backoff_base: float = HTTP_BACKOFF_BASE_SECONDS,
) -> dict[str, Any]:
    """Perform a read-only HTTPS GET with strict allowlist, timeout, retry, and size cap."""
    validate_allowlisted_url(url)
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = session.get(
                url,
                headers={"Accept": "application/json"},
                timeout=timeout,
                verify=True,
                allow_redirects=False,
                stream=True,
            )
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise RuntimeError(f"Network error fetching '{url}': {exc}") from exc

        try:
            if 300 <= response.status_code < 400:
                raise ValueError(
                    f"Redirects are forbidden for security (HTTP {response.status_code})"
                )

            if response.status_code in _RETRYABLE_STATUS_CODES:
                last_error = RuntimeError(
                    f"Transient HTTP {response.status_code} for '{url}'"
                )
                if attempt < max_retries:
                    time.sleep(backoff_base * (2**attempt))
                    continue
                raise last_error

            response.raise_for_status()

            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared_size = int(content_length)
                except ValueError:
                    declared_size = -1
                if declared_size > max_bytes:
                    raise ValueError(
                        f"Declared Content-Length {declared_size} exceeds max_bytes={max_bytes}"
                    )

            chunks: list[bytes] = []
            total_bytes = 0
            for raw_chunk in response.iter_content(chunk_size=16384):
                if not raw_chunk:
                    continue
                total_bytes += len(raw_chunk)
                if total_bytes > max_bytes:
                    raise ValueError(
                        f"Response payload exceeded max_bytes={max_bytes} while streaming"
                    )
                chunks.append(raw_chunk)

            payload_bytes = b"".join(chunks)
            decoded = json.loads(payload_bytes.decode("utf-8"))
            if not isinstance(decoded, dict):
                raise ValueError("Expected JSON object at root of API response")
            return decoded
        finally:
            response.close()

    raise RuntimeError(f"Failed fetching '{url}': {last_error}")


def parse_api_records(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse API JSON payload into a typed DataFrame without actual->forecast fallback."""
    records = payload.get("data", [])
    if not isinstance(records, list):
        raise ValueError("Expected 'data' list in API JSON response")

    rows: list[dict[str, Any]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        intensity = item.get("intensity")
        if not isinstance(intensity, dict):
            intensity = {}
        raw_actual = intensity.get("actual")
        raw_forecast = intensity.get("forecast")
        rows.append(
            {
                TIMESTAMP_COL: item.get("from"),
                "timestamp_to_utc": item.get("to"),
                ACTUAL_COL: float(raw_actual) if raw_actual is not None else float("nan"),
                OFFICIAL_FORECAST_REF_COL: (
                    float(raw_forecast) if raw_forecast is not None else float("nan")
                ),
                "intensity_index": intensity.get("index"),
            }
        )

    if not rows:
        return pd.DataFrame(
            {
                TIMESTAMP_COL: pd.Series(dtype="datetime64[ns, UTC]"),
                "timestamp_to_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                ACTUAL_COL: pd.Series(dtype="float64"),
                OFFICIAL_FORECAST_REF_COL: pd.Series(dtype="float64"),
                "intensity_index": pd.Series(dtype="object"),
            }
        )

    df = pd.DataFrame(rows)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    df["timestamp_to_utc"] = pd.to_datetime(df["timestamp_to_utc"], utc=True)
    df[ACTUAL_COL] = pd.to_numeric(df[ACTUAL_COL], errors="coerce").astype("float64")
    df[OFFICIAL_FORECAST_REF_COL] = pd.to_numeric(
        df[OFFICIAL_FORECAST_REF_COL], errors="coerce"
    ).astype("float64")
    return df


def fetch_carbon_history(
    *,
    start_utc: str = DATA_START_UTC,
    end_utc: str = DATA_END_UTC,
    raw_dir: Path = DATA_RAW_DIR,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch 24 months of UK carbon intensity in safe cached 14-day chunks."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    chunk_ranges = build_chunk_ranges(start_utc, end_utc, chunk_days=API_CHUNK_DAYS)

    chunk_frames: list[pd.DataFrame] = []
    chunks_fetched_from_network = 0
    chunks_loaded_from_cache = 0

    with requests.Session() as session:
        for idx, (chunk_start, chunk_end) in enumerate(chunk_ranges):
            s_api = format_api_utc(chunk_start)
            e_api = format_api_utc(chunk_end)
            s_tag = chunk_start.strftime("%Y%m%dT%H%MZ")
            e_tag = chunk_end.strftime("%Y%m%dT%H%MZ")
            chunk_path = raw_dir / f"chunk_{idx:03d}_{s_tag}_{e_tag}.parquet"

            if chunk_path.exists() and not force:
                chunk_df = pd.read_parquet(chunk_path)
                chunks_loaded_from_cache += 1
            else:
                url = f"{ALLOWED_API_BASE_URL}intensity/{s_api}/{e_api}"
                payload = fetch_json_bounded(session, url)
                chunk_df = parse_api_records(payload)
                chunk_df.to_parquet(chunk_path, index=False)
                chunks_fetched_from_network += 1

            chunk_frames.append(chunk_df)

    start_dt = pd.Timestamp(parse_utc_timestamp(start_utc))
    end_dt = pd.Timestamp(parse_utc_timestamp(end_utc))

    non_empty_frames = [frame for frame in chunk_frames if not frame.empty]
    if non_empty_frames:
        combined = pd.concat(non_empty_frames, ignore_index=True)
    else:
        combined = parse_api_records({"data": []})

    combined[TIMESTAMP_COL] = pd.to_datetime(combined[TIMESTAMP_COL], utc=True)
    combined["timestamp_to_utc"] = pd.to_datetime(
        combined["timestamp_to_utc"], utc=True
    )
    combined = combined[
        (combined[TIMESTAMP_COL] >= start_dt) & (combined[TIMESTAMP_COL] < end_dt)
    ].copy()

    # Prefer rows with non-null actual_gco2_kwh when deduplicating chunk boundaries.
    combined["_has_actual"] = combined[ACTUAL_COL].notna().astype("int8")
    combined = (
        combined.sort_values([TIMESTAMP_COL, "_has_actual"], ascending=[True, False])
        .drop_duplicates(subset=[TIMESTAMP_COL], keep="first")
        .drop(columns=["_has_actual"])
        .sort_values(TIMESTAMP_COL)
        .reset_index(drop=True)
    )

    raw_parquet_path = raw_dir / "carbon_intensity_raw.parquet"
    combined.to_parquet(raw_parquet_path, index=False)

    fetch_stats: dict[str, Any] = {
        "window_start_utc": start_utc,
        "window_end_utc": end_utc,
        "chunk_days": API_CHUNK_DAYS,
        "chunk_count": len(chunk_ranges),
        "chunks_fetched_from_network": chunks_fetched_from_network,
        "chunks_loaded_from_cache": chunks_loaded_from_cache,
        "raw_row_count": int(len(combined)),
    }
    return combined, fetch_stats
