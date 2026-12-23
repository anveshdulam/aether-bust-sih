"""ERA5 24-hour hourly verification window validation (no silent NaN summation)."""

from __future__ import annotations

import datetime
from collections.abc import Sequence

import numpy as np

from app.data.units import convert_precip_to_mm


class ERA5ValidationError(ValueError):
    """Raised when ERA5 verification timestamps, completeness, or values are invalid."""


def validate_era5_hourly_window(
    timestamps: Sequence[datetime.datetime],
    expected_end_utc: datetime.datetime,
) -> None:
    """Assert exactly 24 consecutive hourly UTC steps ending at `expected_end_utc`."""
    if len(timestamps) != 24:
        raise ERA5ValidationError(
            f"Expected exactly 24 hourly ERA5 steps ending {expected_end_utc.isoformat()}, "
            f"got {len(timestamps)}."
        )
    end_norm = (
        expected_end_utc
        if expected_end_utc.tzinfo
        else expected_end_utc.replace(tzinfo=datetime.timezone.utc)
    )
    expected = [end_norm - datetime.timedelta(hours=23 - h) for h in range(24)]
    got = [t if t.tzinfo else t.replace(tzinfo=datetime.timezone.utc) for t in timestamps]
    if got != expected:
        raise ERA5ValidationError(
            f"ERA5 hourly window mismatch: expected [{expected[0].isoformat()} .. {expected[-1].isoformat()}], "
            f"got [{got[0].isoformat()} .. {got[-1].isoformat()}]."
        )


def aggregate_era5_24h_precip(
    hourly_tp: np.ndarray,
    *,
    units: str = "m",
    timestamps: Sequence[datetime.datetime] | None = None,
    expected_end_utc: datetime.datetime | None = None,
    tiny_neg_tol_mm: float = 0.1,
) -> np.ndarray:
    """Sum 24 hourly ERA5 precipitation slices into exact 24h mm accumulation.

    Rejects missing hours, NaNs/infs, and large negative values instead of using `nansum`.
    """
    arr = np.asarray(hourly_tp, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 24:
        raise ERA5ValidationError(
            f"Expected ERA5 hourly precip shape [24, H, W], got {arr.shape}."
        )
    if timestamps is not None and expected_end_utc is not None:
        validate_era5_hourly_window(timestamps, expected_end_utc)
    if not np.isfinite(arr).all():
        bad_h = sorted({int(i) for i in np.argwhere(~np.isfinite(arr))[:, 0]})
        raise ERA5ValidationError(
            f"Non-finite values in ERA5 hourly precipitation at hour offsets {bad_h}."
        )

    mm_hourly = convert_precip_to_mm(arr, units)
    min_val = float(mm_hourly.min())
    if min_val < -tiny_neg_tol_mm:
        raise ERA5ValidationError(
            f"Unexpected negative ERA5 hourly precipitation {min_val:.4f} mm."
        )
    mm_hourly = np.maximum(mm_hourly, np.float32(0.0))
    return np.sum(mm_hourly, axis=0, dtype=np.float32)
