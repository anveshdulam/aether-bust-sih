"""Per-variable Platt scaling calibration (sigma(a * logit(p) + b)).

Compensates for focal-loss class weighting shifts by mapping raw BustNet
probabilities to empirically calibrated probabilities fit on held-out
validation cycles. Falls back cleanly to identity when no calibration
parameters are loaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.constants import VAR_CODES


class PlattCalibrator:
    """Apply per-variable logistic Platt scaling over [T, V, H, W] probabilities."""

    def __init__(self, params: dict[str, dict[str, float]] | None = None):
        self.params: dict[str, dict[str, float]] = params or {}

    @property
    def is_active(self) -> bool:
        return bool(self.params)

    @classmethod
    def from_file(cls, path: str | Path) -> "PlattCalibrator":
        p = Path(path)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        platt = data.get("platt_params") or {}
        if platt:
            return cls(platt)
        # Support legacy temperature-only calibration files if encountered.
        temps = data.get("temperatures") or {}
        if temps:
            converted = {
                k: {"a": 1.0 / max(float(t), 1e-4), "b": 0.0}
                for k, t in temps.items()
            }
            return cls(converted)
        return cls()

    def calibrate(self, probs: np.ndarray) -> np.ndarray:
        """Calibrate [..., V, H, W] probability tensor in [0, 1] without mutating shape."""
        arr = np.asarray(probs, dtype=np.float32)
        if not self.params:
            return arr
        out = arr.copy()
        eps = np.float32(1e-6)
        v_axis = -3 if arr.ndim >= 3 else 0
        for v_idx, v_code in enumerate(VAR_CODES):
            cfg = self.params.get(v_code)
            if not cfg:
                continue
            a = np.float32(cfg.get("a", 1.0))
            b = np.float32(cfg.get("b", 0.0))
            slc = [slice(None)] * arr.ndim
            slc[v_axis] = v_idx
            p_clip = np.clip(out[tuple(slc)], eps, np.float32(1.0) - eps)
            logits = np.log(p_clip / (np.float32(1.0) - p_clip))
            out[tuple(slc)] = 1.0 / (1.0 + np.exp(-(a * logits + b)))
        return np.clip(out, 0.0, 1.0).astype(np.float32)
