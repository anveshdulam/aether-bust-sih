"""Statistical residual baseline detector aligned to canonical VAR_CODES and TAU (Phase 8).

IMPORTANT: `detect_busts()` operates ONLY on verified physical absolute residuals
`abs(forecast - verification)` in canonical target order `(t2m, tp, z500, ws850)`
and canonical physical units `(K, mm/24h, gpm, m/s)`. Never pass raw normalized
model input tensors into this detector.
"""

from __future__ import annotations

import numpy as np

from app.constants import H, TAU, V, VAR_CODES, W

_VAR_LABELS = {
    "t2m": "2m Temperature (K)",
    "tp": "24h Precipitation (mm)",
    "z500": "500hPa Geopotential Height (gpm)",
    "ws850": "850hPa Wind Speed (m/s)",
}


class BaselineDetector:
    """Physical threshold bust detector over verified forecast-vs-reference residuals."""

    def __init__(self, thresholds: dict[str, float] | None = None):
        cfg = thresholds or {k: float(TAU[k]) for k in VAR_CODES}
        base = np.empty((V, H, W), dtype=np.float32)
        for vi, code in enumerate(VAR_CODES):
            base[vi, :, :] = np.float32(cfg[code])
        self.thresholds = base
        self.threshold_map = {code: float(cfg[code]) for code in VAR_CODES}

    def calculate_residuals(self, forecast: np.ndarray, observation: np.ndarray) -> np.ndarray:
        """Compute physical absolute residual `abs(forecast - observation)` over `[T, V, H, W]`."""
        if forecast.shape != observation.shape:
            raise ValueError(f"Shape mismatch: {forecast.shape} vs {observation.shape}")
        if forecast.shape[-3] != V:
            raise ValueError(f"Expected V={V} canonical target channels {VAR_CODES}, got {forecast.shape[-3]}")
        return np.abs(np.asarray(forecast, dtype=np.float32) - np.asarray(observation, dtype=np.float32))

    def detect_busts(self, residuals: np.ndarray) -> np.ndarray:
        """Flag cells where verified physical absolute residuals exceed canonical TAU thresholds."""
        arr = np.asarray(residuals, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != V:
            raise ValueError(f"Expected [T, {V}, H, W] physical absolute residuals, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Residuals contain non-finite values; cannot run baseline detector.")
        thresholds_t = np.broadcast_to(self.thresholds, arr.shape)
        return arr > thresholds_t

    def get_reason(self, v_idx: int, residual_val: float, threshold_val: float) -> str:
        code = VAR_CODES[v_idx] if 0 <= v_idx < len(VAR_CODES) else f"var_{v_idx}"
        label = _VAR_LABELS.get(code, code)
        return f"{label} residual ({residual_val:.2f}) exceeded canonical threshold ({threshold_val:.2f})"
