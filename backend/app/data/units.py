"""Explicit metadata-driven unit conversion (no magnitude guessing)."""

from __future__ import annotations

import numpy as np

_G0 = np.float32(9.80665)


class UnitValidationError(ValueError):
    """Raised when a meteorological field carries missing or unsupported physical units."""


def _norm_unit(units: str | None) -> str:
    if units is None or not str(units).strip():
        raise UnitValidationError("Missing physical units metadata.")
    return str(units).strip().lower().replace("**", "^")


def convert_pressure_to_hpa(arr: np.ndarray, units: str | None) -> np.ndarray:
    """Convert pressure array to hPa using explicit unit metadata."""
    u = _norm_unit(units)
    data = np.asarray(arr, dtype=np.float32)
    if u in {"pa", "pascal", "pascals"}:
        return (data / np.float32(100.0)).astype(np.float32)
    if u in {"hpa", "mb", "millibar", "hectopascal"}:
        return data.astype(np.float32)
    raise UnitValidationError(f"Unsupported pressure unit '{units}' (expected Pa or hPa/mb).")


def convert_precip_to_mm(arr: np.ndarray, units: str | None) -> np.ndarray:
    """Convert precipitation accumulation array to mm using explicit unit metadata."""
    u = _norm_unit(units)
    data = np.asarray(arr, dtype=np.float32)
    if u in {"kg m^-2", "kg m-2", "kg/m^2", "kg/m2", "mm", "millimeter", "millimeters"}:
        # 1 kg/m^2 of liquid water == 1 mm depth
        return data.astype(np.float32)
    if u in {"m", "meter", "meters"}:
        return (data * np.float32(1000.0)).astype(np.float32)
    raise UnitValidationError(
        f"Unsupported precipitation unit '{units}' (expected kg m**-2, mm, or m)."
    )


def convert_geopotential_to_gpm(arr: np.ndarray, units: str | None) -> np.ndarray:
    """Convert geopotential or geopotential height to gpm using explicit unit metadata."""
    u = _norm_unit(units)
    data = np.asarray(arr, dtype=np.float32)
    if u in {"gpm", "m", "meter", "meters"}:
        return data.astype(np.float32)
    if u in {"m^2 s^-2", "m2 s-2", "m^2/s^2", "m2/s2", "j kg^-1", "j kg-1"}:
        return (data / _G0).astype(np.float32)
    raise UnitValidationError(
        f"Unsupported geopotential unit '{units}' (expected gpm, m, or m**2 s**-2)."
    )


def convert_temperature_to_k(arr: np.ndarray, units: str | None) -> np.ndarray:
    """Convert 2m temperature to Kelvin using explicit unit metadata."""
    u = _norm_unit(units)
    data = np.asarray(arr, dtype=np.float32)
    if u in {"k", "kelvin"}:
        return data.astype(np.float32)
    if u in {"c", "degc", "celsius", "degree_celsius"}:
        return (data + np.float32(273.15)).astype(np.float32)
    raise UnitValidationError(f"Unsupported temperature unit '{units}' (expected K or C).")
