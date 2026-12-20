"""Shared timestamp utilities."""

from datetime import datetime, timezone
import pandas as pd


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_timestamps(timestamps: list[str | None]) -> list[str]:
    warnings = []
    parsed = [pd.to_datetime(t, errors="coerce", utc=True) if t else pd.NaT for t in timestamps]
    if any(pd.isna(p) for p in parsed):
        warnings.append("missing_or_unparseable_timestamp")
        return warnings
    if len(parsed) >= 2:
        diffs = [(parsed[i] - parsed[i - 1]).total_seconds() for i in range(1, len(parsed))]
        if any(d <= 0 for d in diffs):
            warnings.append("non_monotonic_timestamp_order")
        if any(d > 15.0 for d in diffs):
            warnings.append(f"timestamp_gap_detected_max_{max(diffs):.1f}s")
    return warnings
