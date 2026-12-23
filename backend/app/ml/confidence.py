"""Explicit separation of bust probability vs no-bust score (Phase 8)."""

from __future__ import annotations

import numpy as np

from app.constants import VAR_CODES, W_CONF


def weighted_bust_probability(bust_prob: np.ndarray) -> np.ndarray:
    """Weighted aggregate bust probability `sum_v w_v * p_v` in `[0, 1]`.

    Input shape: `[T, V, H, W]` (`V=4` ordered as `VAR_CODES`).
    Output shape: `[T, H, W]`. Higher values = HIGHER bust risk.
    """
    arr = np.clip(np.asarray(bust_prob, dtype=np.float32), 0.0, 1.0)
    w = np.array([W_CONF[v] for v in VAR_CODES], dtype=np.float32).reshape(1, len(VAR_CODES), 1, 1)
    return np.clip(np.sum(w * arr, axis=1), 0.0, 1.0).astype(np.float32)


def no_bust_score(bust_prob: np.ndarray) -> np.ndarray:
    """Weighted no-bust score `1 - sum_v w_v * p_v` in `[0, 1]`.

    NOTE: This is the complement of aggregate bust probability — NOT model
    epistemic uncertainty and NOT a bust probability. Never pass this into a
    function expecting `p_bust`.
    """
    return np.clip(1.0 - weighted_bust_probability(bust_prob), 0.0, 1.0).astype(np.float32)


def confidence_index(bust_prob: np.ndarray) -> np.ndarray:
    """Backward-compatible alias for `no_bust_score(bust_prob)` in `[0, 1]`."""
    return no_bust_score(bust_prob)
