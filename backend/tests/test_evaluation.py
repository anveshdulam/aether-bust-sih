"""Deterministic unit tests for Phase 4 evaluation and Platt calibration protocol."""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.evaluation import (
    block_bootstrap_ci,
    compute_operational_metrics,
    compute_reliability_report,
    compute_stratified_reliability,
    evaluate_threshold_sensitivity,
    fit_platt_calibration,
    score_classification,
)


def test_score_classification_uses_fixed_train_reference_separately_from_oracle():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)  # test base rate 0.40
    y_prob = np.full_like(y_true, 0.20)  # matches train rate 0.20
    res = score_classification(y_true, y_prob, train_climatology_rate=0.20)

    assert res["reference_source"] == "train_climatology"
    assert res["reference_rate"] == pytest.approx(0.20, abs=1e-6)
    assert res["base_rate"] == pytest.approx(0.40, abs=1e-6)
    # Forecast equals fixed train reference -> operational BSS == 0.0, oracle BSS < 0.0
    assert res["bss"] == pytest.approx(0.0, abs=1e-6)
    assert res["bss_oracle_test"] < 0.0


def test_per_variable_reliability_exposes_single_variable_miscalibration():
    rng = np.random.default_rng(7)
    n, t, v, h, w = 4, 2, 4, 8, 8
    yt = np.zeros((n, t, v, h, w), dtype=np.float32)
    yp = np.zeros((n, t, v, h, w), dtype=np.float32)

    # Variables 0, 1, 3 are well-calibrated around 0.10
    for vi in (0, 1, 3):
        p = rng.uniform(0.05, 0.15, size=(n, t, h, w)).astype(np.float32)
        yp[:, :, vi] = p
        yt[:, :, vi] = (rng.uniform(0.0, 1.0, size=(n, t, h, w)) < p).astype(np.float32)

    # Variable 2 (z500) is severely overconfident: predicts 0.90 when true rate is 0.0
    yp[:, :, 2] = 0.90
    yt[:, :, 2] = 0.0

    rep = compute_stratified_reliability(yt, yp, n_bins=10, seed=42)
    assert rep["by_variable"]["z500"]["ece"] > 0.85
    assert rep["by_variable"]["z500"]["ece"] > rep["pooled_diagnostic_only"]["ece"]
    assert "day_1" in rep["by_variable_lead"]["t2m"]
    assert "day_2" in rep["by_variable_lead"]["z500"]


def test_block_bootstrap_ci_resamples_clusters_and_bounds_point():
    rng = np.random.default_rng(123)
    # 8 cycles, 4 event clusters
    yt = np.zeros((8, 2, 4, 4), dtype=np.float32)
    yp = np.zeros((8, 2, 4, 4), dtype=np.float32)
    for i in range(8):
        yt[i] = (rng.uniform(0, 1, size=(2, 4, 4)) < (0.15 + 0.05 * (i % 4))).astype(np.float32)
        yp[i] = np.clip(yt[i] * 0.6 + rng.uniform(0.0, 0.35, size=(2, 4, 4)), 0.0, 1.0)

    clusters = np.array(["e1", "e1", "e2", "e2", "e3", "e3", "e4", "e4"])
    ci = block_bootstrap_ci(
        yt,
        yp,
        lambda a, b: score_classification(a, b, train_climatology_rate=0.2)["brier"],
        cluster_ids=clusters,
        n_resamples=60,
        seed=42,
    )
    assert ci["unit"] == "event_cluster"
    assert ci["n_units"] == 4
    assert ci["n_resamples"] == 60
    assert ci["ci_low"] <= ci["ci_high"]
    assert np.isfinite(ci["point"])


def test_regression_and_operational_metrics_exact_values():
    from app.ml.evaluation import score_regression

    et = np.array([1.0, 2.0, 4.0, 5.0], dtype=np.float32)
    ep = np.array([2.0, 2.0, 3.0, 7.0], dtype=np.float32)
    bm = np.array([0, 0, 1, 1], dtype=np.float32)
    reg = score_regression(et, ep, bust_mask=bm)
    assert reg["mae"] == pytest.approx(1.0, abs=1e-4)
    assert reg["bias"] == pytest.approx(0.5, abs=1e-4)
    assert reg["rmse"] == pytest.approx(np.sqrt(1.5), abs=1e-4)
    assert reg["pearson_r"] > 0.8
    assert reg["bust"]["count"] == 2
    assert reg["non_bust"]["count"] == 2

    # Contingency test at threshold 0.5: TP=2, FP=1, FN=1, TN=2
    yt = np.array([[[1, 1, 0], [1, 0, 0]]], dtype=np.float32)  # [N=1, T=2, cells=3]
    yp = np.array([[[0.8, 0.2, 0.7], [0.9, 0.1, 0.3]]], dtype=np.float32)
    op = compute_operational_metrics(yt, yp, thresholds=(0.5,))[0]
    assert (op["tp"], op["fp"], op["fn"], op["tn"]) == (2, 1, 1, 2)
    assert op["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert op["recall_pod"] == pytest.approx(2 / 3, abs=1e-4)
    assert op["far"] == pytest.approx(1 / 3, abs=1e-4)
    assert op["csi"] == pytest.approx(2 / 4, abs=1e-4)
    assert op["missed_event_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert op["mean_earliest_warning_lead_day"] == 1.0


def test_platt_calibration_reproducible_stratified_and_detects_bound_hit():
    rng = np.random.default_rng(99)
    n, t, v, h, w = 4, 2, 4, 16, 16
    cp = np.zeros((n, t, v, h, w), dtype=np.float32)
    cy = np.zeros((n, t, v, h, w), dtype=np.float32)

    # Channel 0: severely under-confident logits (requires a >> 2.5 -> hits upper bound!)
    true_p = rng.uniform(0.01, 0.99, size=(n, t, h, w)).astype(np.float32)
    cy[:, :, 0] = (rng.uniform(0.0, 1.0, size=(n, t, h, w)) < true_p).astype(np.float32)
    logits = np.log(true_p / (1.0 - true_p)) / 5.0  # compressed 5x -> true Platt a ≈ 5.0
    cp[:, :, 0] = 1.0 / (1.0 + np.exp(-logits))

    # Channels 1..3: standard synthetic calibration data
    for vi in (1, 2, 3):
        p = rng.uniform(0.1, 0.9, size=(n, t, h, w)).astype(np.float32)
        cp[:, :, vi] = p
        cy[:, :, vi] = (rng.uniform(0.0, 1.0, size=(n, t, h, w)) < p).astype(np.float32)

    p1, d1 = fit_platt_calibration(
        cp,
        cy,
        bounds=((0.05, 2.5), (-8.0, 2.0)),
        wide_bounds=((0.05, 6.0), (-12.0, 4.0)),
        max_samples=500,
        seed=42,
        run_wide_sensitivity=True,
    )
    p2, d2 = fit_platt_calibration(
        cp,
        cy,
        bounds=((0.05, 2.5), (-8.0, 2.0)),
        wide_bounds=((0.05, 6.0), (-12.0, 4.0)),
        max_samples=500,
        seed=42,
        run_wide_sensitivity=True,
    )
    assert p1 == p2
    assert d1["sampling"] == "stratified_by_cycle_and_lead_day"
    assert d1["variables"]["t2m"]["a_hit_upper_bound"] is True
    assert d1["variables"]["t2m"]["wide_bound_sensitivity"]["a"] > 2.5
    assert "optimizer_success" in d1["variables"]["t2m"]

    sens = evaluate_threshold_sensitivity(np.array([1.0, 2.5, 3.5, 5.0]), np.array([0.1, 0.4, 0.7, 0.9]), [2.0, 3.0, 4.0])
    assert [r["threshold"] for r in sens] == [2.0, 3.0, 4.0]
    assert sens[0]["positive_count"] == 3 and sens[2]["positive_count"] == 1
