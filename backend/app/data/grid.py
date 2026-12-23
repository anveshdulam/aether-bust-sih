"""Grid coordinate validation and India 0.25deg south-up regridding."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from app.constants import H, LAMBDA_MAX, LAMBDA_MIN, PHI_MAX, PHI_MIN, W, lat_vector, lon_vector


class GridValidationError(ValueError):
    """Raised when source grid coordinates cannot safely cover the target domain."""


def _normalize_axes(
    field_2d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(field_2d, dtype=np.float32)
    la = np.asarray(lats, dtype=np.float64)
    lo = np.asarray(lons, dtype=np.float64)

    if arr.ndim != 2:
        raise GridValidationError(f"Expected 2D field, got shape {arr.shape}")
    if la.ndim != 1 or lo.ndim != 1:
        raise GridValidationError(f"Expected 1D lat/lon vectors, got {la.shape}, {lo.shape}")
    if arr.shape != (la.size, lo.size):
        raise GridValidationError(
            f"Field shape {arr.shape} does not match coordinate sizes ({la.size}, {lo.size})"
        )
    if not (np.isfinite(la).all() and np.isfinite(lo).all()):
        raise GridValidationError("Coordinate vectors contain non-finite values.")

    if lo.max() > 180.0 and LAMBDA_MIN >= 0.0:
        lo = np.where(lo > 180.0, lo - 360.0, lo)

    if la.size >= 2:
        la_diffs = np.diff(la)
        if np.all(la_diffs < 0):
            la = la[::-1]
            arr = arr[::-1, :]
        elif not np.all(la_diffs > 0):
            raise GridValidationError("Latitude axis is not strictly monotonic.")

    if lo.size >= 2:
        order = np.argsort(lo, kind="mergesort")
        lo = lo[order]
        arr = arr[:, order]
        if not np.all(np.diff(lo) > 0):
            raise GridValidationError("Longitude axis contains duplicate coordinates.")

    return arr, la, lo


def regrid_to_india_south_up(
    field_2d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    allow_extrapolation: bool = False,
    min_finite_fraction: float = 1.0,
    target_lat: np.ndarray | None = None,
    target_lon: np.ndarray | None = None,
) -> np.ndarray:
    """Regrid a 2D field onto the canonical `[128, 128]` south-up India grid.

    Rejects domain-boundary extrapolation and excessive NaN coverage by default.
    """
    arr, la, lo = _normalize_axes(field_2d, lats, lons)
    tgt_lat = lat_vector() if target_lat is None else np.asarray(target_lat, dtype=np.float32)
    tgt_lon = lon_vector() if target_lon is None else np.asarray(target_lon, dtype=np.float32)

    lat_min_t = float(tgt_lat.min())
    lat_max_t = float(tgt_lat.max())
    lon_min_t = float(tgt_lon.min())
    lon_max_t = float(tgt_lon.max())

    if not allow_extrapolation:
        eps = 1e-5
        if la[0] > lat_min_t + eps or la[-1] < lat_max_t - eps:
            raise GridValidationError(
                f"Latitude range [{la[0]:.3f}, {la[-1]:.3f}] does not cover target "
                f"[{lat_min_t:.3f}, {lat_max_t:.3f}] (PHI_MIN={PHI_MIN}, PHI_MAX={PHI_MAX})."
            )
        if lo[0] > lon_min_t + eps or lo[-1] < lon_max_t - eps:
            raise GridValidationError(
                f"Longitude range [{lo[0]:.3f}, {lo[-1]:.3f}] does not cover target "
                f"[{lon_min_t:.3f}, {lon_max_t:.3f}] (LAMBDA_MIN={LAMBDA_MIN}, LAMBDA_MAX={LAMBDA_MAX})."
            )

    interp = RegularGridInterpolator(
        (la, lo),
        arr,
        method="linear",
        bounds_error=False,
        fill_value=None if allow_extrapolation else np.nan,
    )
    yy, xx = np.meshgrid(tgt_lat, tgt_lon, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], axis=-1)
    out = interp(pts).reshape(len(tgt_lat), len(tgt_lon)).astype(np.float32)

    finite_frac = float(np.isfinite(out).mean()) if out.size else 0.0
    if finite_frac < min_finite_fraction:
        raise GridValidationError(
            f"Regridded field finite coverage {finite_frac:.4f} < required {min_finite_fraction:.4f} "
            f"(target shape {(H, W)})."
        )
    return out
