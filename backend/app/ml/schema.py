"""Canonical loader and strict validators for BustNet feature and target schemas (Phase 3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.constants import C, CHANNEL_CODES, H, T, TAU, V, VAR_CODES, W, W_CONF

_ML_DIR = Path(__file__).resolve().parent
FEATURE_SCHEMA_PATH = _ML_DIR / "feature_schema.json"
TARGET_SCHEMA_PATH = _ML_DIR / "target_schema.json"
NORM_STATS_PATH = _ML_DIR / "norm_stats.json"


class SchemaContractError(ValueError):
    """Raised when feature/target schema JSON drifts from code constants or tensor order."""


def load_feature_schema(path: Path = FEATURE_SCHEMA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_target_schema(path: Path = TARGET_SCHEMA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_schema_matches_constants(
    feature_schema: dict | None = None,
    target_schema: dict | None = None,
    norm_stats: dict | None = None,
) -> None:
    """Assert canonical JSON schemas agree identically with `app.constants` and `norm_stats.json`."""
    fs = load_feature_schema() if feature_schema is None else feature_schema
    ts = load_target_schema() if target_schema is None else target_schema
    ns = json.loads(NORM_STATS_PATH.read_text(encoding="utf-8")) if norm_stats is None else norm_stats

    dom = fs["domain"]
    if (dom["height"], dom["width"]) != (H, W):
        raise SchemaContractError(f"Domain shape {(dom['height'], dom['width'])} != {(H, W)}")
    if len(fs["temporal"]["lead_days"]) != T:
        raise SchemaContractError(f"Lead days count {len(fs['temporal']['lead_days'])} != {T}")

    channels = sorted(fs["channels"], key=lambda ch: ch["index"])
    if len(channels) != C:
        raise SchemaContractError(f"Feature channel count {len(channels)} != {C}")
    if [ch["index"] for ch in channels] != list(range(C)):
        raise SchemaContractError("Feature channel indices must be contiguous 0..C-1")
    codes = tuple(ch["code"] for ch in channels)
    if codes != CHANNEL_CODES:
        raise SchemaContractError(f"Feature channel order {codes} != constants {CHANNEL_CODES}")

    if len(ns.get("MU", [])) != C or len(ns.get("SIGMA", [])) != C:
        raise SchemaContractError("norm_stats.json MU/SIGMA length does not match C")
    if any(float(s) <= 0.0 for s in ns["SIGMA"]):
        raise SchemaContractError("norm_stats.json SIGMA contains non-positive values")

    targets = sorted(ts["targets"], key=lambda tg: tg["index"])
    if len(targets) != V:
        raise SchemaContractError(f"Target count {len(targets)} != {V}")
    if [tg["index"] for tg in targets] != list(range(V)):
        raise SchemaContractError("Target indices must be contiguous 0..V-1")
    t_codes = tuple(tg["code"] for tg in targets)
    if t_codes != VAR_CODES:
        raise SchemaContractError(f"Target order {t_codes} != constants {VAR_CODES}")

    for tg in targets:
        code = tg["code"]
        src_idx = tg["forecast_input_channel_index"]
        if codes[src_idx] != code:
            raise SchemaContractError(
                f"Target '{code}' points to input channel {src_idx} ('{codes[src_idx]}')"
            )
        if abs(float(tg["primary_threshold"]) - float(TAU[code])) > 1e-6:
            raise SchemaContractError(f"Threshold mismatch for '{code}': {tg['primary_threshold']} != {TAU[code]}")
        if abs(float(tg["confidence_weight"]) - float(W_CONF[code])) > 1e-6:
            raise SchemaContractError(
                f"Confidence weight mismatch for '{code}': {tg['confidence_weight']} != {W_CONF[code]}"
            )


def compute_signed_and_abs_error(
    forecast: np.ndarray,
    verification: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed (`forecast - verification`) and absolute (`abs(signed_error)`) error tensors."""
    f = np.asarray(forecast, dtype=np.float32)
    v = np.asarray(verification, dtype=np.float32)
    if f.shape != v.shape:
        raise SchemaContractError(f"Forecast shape {f.shape} != verification shape {v.shape}")
    if not (np.isfinite(f).all() and np.isfinite(v).all()):
        raise SchemaContractError("Non-finite values in forecast or verification error inputs")
    signed = (f - v).astype(np.float32)
    absolute = np.abs(signed).astype(np.float32)
    return signed, absolute
