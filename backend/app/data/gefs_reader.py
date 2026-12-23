"""GEFS ensemble spread reader contracts (explicit 6h APCP spread semantics, NaN on missing)."""

from __future__ import annotations

import numpy as np


def gefs_spread_patterns_for_lead(lead_day: int) -> list[tuple[str, str]]:
    """Exact NOAA GEFS `gespr` `.idx` patterns verified against `noaa-gefs-pds`.

    Note: GEFS `gespr` provides 6-hour accumulation spread (`{fhr-6}-{fhr} hour acc fcst:ens std dev`),
    NOT 24-hour cumulative precipitation spread. It is tagged explicitly as `tp_6h_spread`.
    """
    fhr = lead_day * 24
    return [
        (f":TMP:2 m above ground:{fhr} hour fcst:ens std dev", "t2m"),
        (f":APCP:surface:{fhr - 6}-{fhr} hour acc fcst:ens std dev", "tp_6h_spread"),
        (f":HGT:500 mb:{fhr} hour fcst:ens std dev", "z500"),
        (f":UGRD:850 mb:{fhr} hour fcst:ens std dev", "u850"),
        (f":VGRD:850 mb:{fhr} hour fcst:ens std dev", "v850"),
    ]


def summarize_gefs_availability(
    spr_cube: np.ndarray,
    var_codes: tuple[str, ...] = ("t2m", "tp", "z500", "ws850"),
) -> dict[str, float]:
    """Compute per-variable finite fraction across `[T, V, H, W]` GEFS spread cube."""
    arr = np.asarray(spr_cube, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[1] != len(var_codes):
        raise ValueError(
            f"Expected GEFS spread shape [T, {len(var_codes)}, H, W], got {arr.shape}."
        )
    return {
        var_codes[vi]: float(np.isfinite(arr[:, vi]).mean())
        for vi in range(len(var_codes))
    }
