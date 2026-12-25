"""Strict GFS cumulative-to-daily precipitation validation and deaccumulation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from app.data.grib_metadata import GribValidationError, step_range_matches_hours


class PrecipitationValidationError(ValueError):
    """Raised when precipitation fields fail accumulation, reset, or finiteness checks."""


def validate_gfs_cumulative_step_ranges(step_ranges: Sequence[str | int]) -> None:
    """Assert lead `d` (`1..T`) has exact cumulative `0-{24*d}` hour `stepRange`."""
    for lead_idx, raw_step in enumerate(step_ranges):
        expected_end = (lead_idx + 1) * 24
        if not step_range_matches_hours(raw_step, 0, expected_end):
            raise GribValidationError(
                f"Lead day {lead_idx + 1}: expected cumulative APCP stepRange '0-{expected_end}', "
                f"got '{raw_step}'."
            )


def deaccumulate_daily_precip(
    tp_cum_all: np.ndarray,
    *,
    tol_mm: float = 0.1,
    max_reset_mm: float = 1.0,
) -> np.ndarray:
    """Convert cumulative `[T, H, W]` GFS precipitation (`0-24h, 0-48h, ..., 0-240h`) to 24h increments.

    - Rejects non-finite values and invalid shapes.
    - Rejects negative initial accumulation (`< -tol_mm`).
    - Clamps tiny floating-point rounding noise (`[-tol_mm, 0)`) to `0.0`.
    - Raises `PrecipitationValidationError` on large negative drops (`< -max_reset_mm`)
      that indicate an accumulation reset, bucket mismatch, or corrupt GRIB record.
    """
    arr = np.asarray(tp_cum_all, dtype=np.float32)
    if arr.ndim != 3:
        raise PrecipitationValidationError(
            f"Expected cumulative precip shape [T, H, W], got {arr.shape}."
        )
    if not np.isfinite(arr).all():
        bad_t = sorted({int(i) for i in np.argwhere(~np.isfinite(arr))[:, 0]})
        raise PrecipitationValidationError(
            f"Non-finite values in cumulative precipitation at lead indices {bad_t}."
        )

    day0_min = float(arr[0].min())
    if day0_min < -max_reset_mm:
        y, x = np.unravel_index(int(np.argmin(arr[0])), arr[0].shape)
        raise PrecipitationValidationError(
            f"Negative Day 1 cumulative precipitation {day0_min:.3f} mm at cell ({y}, {x})."
        )
    if day0_min < -tol_mm:
        y, x = np.unravel_index(int(np.argmin(arr[0])), arr[0].shape)
        raise PrecipitationValidationError(
            f"Negative Day 1 cumulative precipitation {day0_min:.3f} mm exceeds rounding "
            f"tolerance -{tol_mm:.3f} mm at cell ({y}, {x})."
        )

    daily = np.empty_like(arr, dtype=np.float32)
    daily[0] = np.where((arr[0] < 0.0) & (arr[0] >= -tol_mm), np.float32(0.0), arr[0])

    for d_idx in range(1, arr.shape[0]):
        diff = arr[d_idx] - arr[d_idx - 1]
        min_diff = float(diff.min())
        if min_diff < -max_reset_mm:
            y, x = np.unravel_index(int(np.argmin(diff)), diff.shape)
            raise PrecipitationValidationError(
                f"Precipitation reset/corruption at lead day {d_idx + 1}: "
                f"diff={min_diff:.3f} mm (prev={float(arr[d_idx - 1, y, x]):.3f}, "
                f"curr={float(arr[d_idx, y, x]):.3f}) at cell ({y}, {x})."
            )
        if min_diff < -tol_mm:
            # Between -max_reset_mm and -tol_mm: log-worthy minor drift, reject to avoid silent masking
            raise PrecipitationValidationError(
                f"Precipitation negative diff {min_diff:.3f} mm exceeds rounding tolerance "
                f"-{tol_mm:.3f} mm at lead day {d_idx + 1}."
            )
        daily[d_idx] = np.maximum(diff, np.float32(0.0))

    return daily
