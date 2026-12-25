"""Unit tests for BustNet V3.1 evaluation upgrades (wide Platt, optimal thresholds, GEFS meta-blender)."""

from __future__ import annotations

import numpy as np

from app.ml.evaluation import (
    DEFAULT_PLATT_BOUNDS,
    apply_gefs_meta_blender,
    fit_gefs_meta_blender,
    fit_platt_calibration,
    score_classification,
    select_optimal_thresholds,
)


def test_default_platt_bounds_raised_to_6():
    assert DEFAULT_PLATT_BOUNDS[0] == (0.05, 6.0)
    rng = np.random.default_rng(7)
    n, t, v, h, w = 4, 2, 4, 16, 16
    true_p = rng.uniform(0.01, 0.99, size=(n, t, h, w)).astype(np.float32)
    cy = np.zeros((n, t, v, h, w), dtype=np.float32)
    cp = np.full((n, t, v, h, w), 0.5, dtype=np.float32)
    cy[:, :, 0] = (rng.uniform(0, 1, size=(n, t, h, w)) < true_p).astype(np.float32)
    cp[:, :, 0] = 1.0 / (1.0 + np.exp(-np.log(true_p / (1.0 - true_p)) / 3.2))
    for vi in (1, 2, 3):
        p = rng.uniform(0.1, 0.9, size=(n, t, h, w)).astype(np.float32)
        cp[:, :, vi] = p
        cy[:, :, vi] = (rng.uniform(0, 1, size=(n, t, h, w)) < p).astype(np.float32)
    params, diag = fit_platt_calibration(cp, cy, max_samples=500, seed=42)
    assert params["t2m"]["a"] > 2.5
    assert diag["variables"]["t2m"]["a_hit_upper_bound"] is False


def test_select_optimal_thresholds_picks_low_threshold_for_conservative_probs():
    rng = np.random.default_rng(11)
    n, t, v, h, w = 2, 2, 4, 16, 16
    cy = np.zeros((n, t, v, h, w), dtype=np.float32)
    cp = np.full((n, t, v, h, w), 0.05, dtype=np.float32)
    # Channel 3 (ws850) emits conservative 0.22 probabilities on true positives
    mask = rng.uniform(0, 1, size=(n, t, h, w)) < 0.12
    cy[:, :, 3][mask] = 1.0
    cp[:, :, 3][mask] = 0.22
    for vi in (0, 1, 2):
        cy[:, :, vi] = (rng.uniform(0, 1, size=(n, t, h, w)) < 0.2).astype(np.float32)
        cp[:, :, vi] = np.clip(cy[:, :, vi] * 0.55 + rng.uniform(0.0, 0.35, size=(n, t, h, w)), 0.0, 1.0)
    rec = select_optimal_thresholds(cp, cy)
    assert rec["ws850"]["threshold"] <= 0.25
    assert rec["ws850"]["csi"] > 0.9
    assert rec["t2m"]["threshold"] >= 0.35


def test_gefs_meta_blender_improves_z500_and_falls_back_on_missing_gefs():
    rng = np.random.default_rng(21)
    n, t, v, h, w = 6, 3, 4, 12, 12
    cp = np.full((n, t, v, h, w), 0.15, dtype=np.float32)
    cy = np.zeros((n, t, v, h, w), dtype=np.float32)
    gefs = []
    for i in range(n):
        g = np.zeros((t, v, h, w), dtype=np.float32)
        # Strong z500 signal in GEFS spread, weak flat BustNet p=0.15
        sp = rng.normal(0.0, 1.0, size=(t, h, w)).astype(np.float32)
        g[:, 2] = sp
        if i == 0:
            # Simulate NaN missing slice fallback
            g[0, 2] = np.nan
        cy[i, :, 2] = (sp > 1.2).astype(np.float32)
        # Constant degenerate GEFS spread on ws850 (channel 3)
        g[:, 3] = 1.0
        cy[i, :, 3] = (rng.uniform(0, 1, size=(t, h, w)) < 0.15).astype(np.float32)
        gefs.append(g)

    blender = fit_gefs_meta_blender(cp, gefs, cy, max_samples=5000, seed=42)
    assert blender["z500"]["enabled"] is True
    assert blender["ws850"]["enabled"] is False

    # Missing GEFS cycle returns untouched BustNet probability (no NaNs!)
    gefs_missing = [None] + gefs[1:]
    blended = apply_gefs_meta_blender(cp, gefs_missing, blender)
    assert np.isfinite(blended).all()
    assert np.allclose(blended[0, :, 2], cp[0, :, 2])

    sc_base = score_classification(cy[1:, :, 2], cp[1:, :, 2], train_climatology_rate=0.12)
    sc_hyb = score_classification(cy[1:, :, 2], blended[1:, :, 2], train_climatology_rate=0.12)
    assert sc_hyb["pr_auc"] > sc_base["pr_auc"] + 0.5
    assert sc_hyb["brier"] < sc_base["brier"]
