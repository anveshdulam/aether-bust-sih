"""Canonical evaluation, calibration diagnostics, and benchmarking helpers (Phase 4).

Implements the scientific evaluation contract for BustNet:
- Fixed train-derived climatology Brier Skill Score (BSS) reference (test oracle labeled separately)
- Per-variable and per-lead reliability diagrams, ECE, calibration slope & intercept
- Cycle- / event-level block bootstrap 95% confidence intervals (never treating grid cells as i.i.d.)
- Error-magnitude regression evaluation (MAE, RMSE, bias, Pearson r, Spearman r, bust vs non-bust)
- Operational contingency metrics (precision, recall/POD, FAR, CSI, missed-event rate, warning lead)
- Threshold sensitivity sweeps using target_schema.json definitions
- Reproducible stratified Platt calibration fitting with optimizer status & bound-hit tracking
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from app.constants import VAR_CODES

DEFAULT_OPERATIONAL_THRESHOLDS = (0.20, 0.35, 0.50, 0.70)
DEFAULT_PLATT_BOUNDS = ((0.05, 6.0), (-12.0, 4.0))
WIDE_PLATT_BOUNDS = ((0.05, 10.0), (-16.0, 6.0))


def _safe_brier_skill(brier: float, brier_ref: float) -> float | None:
    if not np.isfinite(brier) or not np.isfinite(brier_ref) or brier_ref <= 1e-12:
        return None
    return float(1.0 - (brier / brier_ref))


def score_classification(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    train_climatology_rate: float | None = None,
) -> dict[str, Any]:
    """Score binary bust probabilities against a fixed train-derived climatology reference.

    When `train_climatology_rate` is provided, `bss` uses the operational Brier reference
    `mean((y_true - train_climatology_rate)^2)`. Test-period oracle `bss_oracle_test` is
    computed separately for scientific context only.
    """
    yt_all = np.asarray(y_true, dtype=np.float64).ravel()
    yp_all = np.asarray(y_prob, dtype=np.float64).ravel()
    mask = np.isfinite(yt_all) & np.isfinite(yp_all)
    if not mask.any():
        return {"valid_count": 0, "error": "no_finite_samples"}

    yt = (yt_all[mask] > 0.5).astype(np.float64)
    yp = np.clip(yp_all[mask], 0.0, 1.0)
    base_rate = float(yt.mean())
    brier = float(brier_score_loss(yt, yp))

    ref_rate = float(train_climatology_rate) if train_climatology_rate is not None else base_rate
    ref_source = "train_climatology" if train_climatology_rate is not None else "test_oracle_fallback"
    brier_ref = float(np.mean((yt - ref_rate) ** 2))
    bss = _safe_brier_skill(brier, brier_ref)

    brier_oracle = base_rate * (1.0 - base_rate)
    bss_oracle = _safe_brier_skill(brier, brier_oracle)

    has_both = 0.0 < float(yt.sum()) < float(yt.size)
    pr_auc = float(average_precision_score(yt, yp)) if has_both else None
    auroc = float(roc_auc_score(yt, yp)) if has_both else None

    return {
        "valid_count": int(yt.size),
        "positive_count": int(yt.sum()),
        "base_rate": round(base_rate, 6),
        "reference_rate": round(ref_rate, 6),
        "reference_source": ref_source,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "auroc": round(auroc, 6) if auroc is not None else None,
        "brier": round(brier, 6),
        "brier_ref": round(brier_ref, 6),
        "bss": round(bss, 6) if bss is not None else None,
        "bss_oracle_test": round(bss_oracle, 6) if bss_oracle is not None else None,
    }


def _fit_calibration_slope_intercept(yt: np.ndarray, yp: np.ndarray, max_samples: int = 100_000, seed: int = 42) -> tuple[float | None, float | None]:
    """Fit logistic recalibration slope and intercept on logit(p) for diagnostics."""
    if yt.size < 10 or not (0.0 < yt.sum() < yt.size):
        return None, None
    rng = np.random.default_rng(seed)
    if yt.size > max_samples:
        idx = rng.choice(yt.size, size=max_samples, replace=False)
        yt_s, yp_s = yt[idx], yp[idx]
    else:
        yt_s, yp_s = yt, yp
    if not (0.0 < yt_s.sum() < yt_s.size):
        return None, None
    p_clip = np.clip(yp_s, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))

    def _nll(ab: np.ndarray) -> float:
        z = np.clip(ab[0] * logits + ab[1], -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - yt_s * z) + 1e-6 * (ab[0] ** 2 + ab[1] ** 2))

    res = scipy_minimize(_nll, x0=np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0.01, 20.0), (-20.0, 20.0)])
    if not res.success:
        return None, None
    return round(float(res.x[0]), 4), round(float(res.x[1]), 4)


def compute_reliability_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute uniform-bin reliability diagram, ECE, Brier score, and calibration slope/intercept."""
    yt_all = np.asarray(y_true, dtype=np.float64).ravel()
    yp_all = np.asarray(y_prob, dtype=np.float64).ravel()
    mask = np.isfinite(yt_all) & np.isfinite(yp_all)
    if not mask.any():
        return {"valid_count": 0, "ece": None, "brier": None, "slope": None, "intercept": None, "bins": []}

    yt = (yt_all[mask] > 0.5).astype(np.float64)
    yp = np.clip(yp_all[mask], 0.0, 1.0)
    total = float(yt.size)
    bins = []
    ece = 0.0
    for bi in range(n_bins):
        lo = bi / n_bins
        hi = (bi + 1) / n_bins
        bm = (yp >= lo) & (yp < hi if bi < n_bins - 1 else yp <= hi)
        if not bm.any():
            continue
        cnt = int(bm.sum())
        mp = float(yp[bm].mean())
        ef = float(yt[bm].mean())
        ece += (cnt / total) * abs(ef - mp)
        bins.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_pred": round(mp, 4),
                "empirical_freq": round(ef, 4),
                "abs_gap": round(abs(ef - mp), 4),
            }
        )
    slope, intercept = _fit_calibration_slope_intercept(yt, yp, seed=seed)
    return {
        "valid_count": int(yt.size),
        "brier": round(float(brier_score_loss(yt, yp)), 6),
        "ece": round(float(ece), 6),
        "slope": slope,
        "intercept": intercept,
        "bins": bins,
    }


def compute_stratified_reliability(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    var_codes: tuple[str, ...] = VAR_CODES,
    n_bins: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute reliability diagnostics pooled, per-variable, and per-(variable, lead_day).

    Expects shape `[N, T, V, H, W]`.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 5:
        raise ValueError(f"Expected matching [N, T, V, H, W] arrays, got {yt.shape} and {yp.shape}")

    _, t_dim, v_dim, _, _ = yt.shape
    if v_dim != len(var_codes):
        raise ValueError(f"Variable dim {v_dim} != len(var_codes) {len(var_codes)}")

    by_variable: dict[str, Any] = {}
    by_variable_lead: dict[str, dict[str, Any]] = {}
    for vi, vc in enumerate(var_codes):
        by_variable[vc] = compute_reliability_report(yt[:, :, vi], yp[:, :, vi], n_bins=n_bins, seed=seed + vi)
        lead_map: dict[str, Any] = {}
        for ti in range(t_dim):
            lead_map[f"day_{ti + 1}"] = compute_reliability_report(
                yt[:, ti, vi], yp[:, ti, vi], n_bins=n_bins, seed=seed + vi * 100 + ti
            )
        by_variable_lead[vc] = lead_map

    return {
        "pooled_diagnostic_only": compute_reliability_report(yt, yp, n_bins=n_bins, seed=seed),
        "by_variable": by_variable,
        "by_variable_lead": by_variable_lead,
    }


def score_regression(
    err_true: np.ndarray,
    err_pred: np.ndarray,
    bust_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute error-magnitude regression metrics (MAE, RMSE, bias, Pearson r, Spearman r)."""
    et_all = np.asarray(err_true, dtype=np.float64).ravel()
    ep_all = np.asarray(err_pred, dtype=np.float64).ravel()
    mask = np.isfinite(et_all) & np.isfinite(ep_all)
    if not mask.any():
        return {"valid_count": 0, "error": "no_finite_samples"}

    et = et_all[mask]
    ep = ep_all[mask]
    diff = ep - et
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))

    pearson_val = None
    spearman_val = None
    if et.size >= 3 and np.std(et) > 1e-12 and np.std(ep) > 1e-12:
        pr = pearsonr(et, ep)
        pearson_val = round(float(pr.statistic), 4) if np.isfinite(pr.statistic) else None
        # Cap Spearman input size for huge grids deterministically
        if et.size > 200_000:
            rng = np.random.default_rng(42)
            idx = rng.choice(et.size, size=200_000, replace=False)
            sr = spearmanr(et[idx], ep[idx])
        else:
            sr = spearmanr(et, ep)
        spearman_val = round(float(sr.statistic), 4) if np.isfinite(sr.statistic) else None

    out: dict[str, Any] = {
        "valid_count": int(et.size),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "bias": round(bias, 4),
        "pearson_r": pearson_val,
        "spearman_r": spearman_val,
        "mean_true": round(float(et.mean()), 4),
        "mean_pred": round(float(ep.mean()), 4),
    }

    if bust_mask is not None:
        bm = np.asarray(bust_mask).ravel()[mask] > 0.5
        for label, sel in (("bust", bm), ("non_bust", ~bm)):
            if sel.any():
                d_s = ep[sel] - et[sel]
                out[label] = {
                    "count": int(sel.sum()),
                    "mae": round(float(np.mean(np.abs(d_s))), 4),
                    "rmse": round(float(np.sqrt(np.mean(d_s ** 2))), 4),
                    "bias": round(float(np.mean(d_s)), 4),
                }
            else:
                out[label] = {"count": 0, "mae": None, "rmse": None, "bias": None}
    return out


def compute_operational_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: tuple[float, ...] = DEFAULT_OPERATIONAL_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Compute operational warning metrics at predeclared risk thresholds.

    Accepts `[N, T, H, W]` (preferred, enables cycle-level warning lead-time) or any shape.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt_f = (yt[mask] > 0.5)
    yp_f = np.clip(yp[mask], 0.0, 1.0)

    rows = []
    for thr in thresholds:
        pred_pos = yp_f >= float(thr)
        tp = int((pred_pos & yt_f).sum())
        fp = int((pred_pos & ~yt_f).sum())
        fn = int((~pred_pos & yt_f).sum())
        tn = int((~pred_pos & ~yt_f).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        pod = tp / (tp + fn) if (tp + fn) > 0 else None  # recall
        far = fp / (tp + fp) if (tp + fp) > 0 else None  # false-alarm ratio
        csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None
        missed_rate = fn / (tp + fn) if (tp + fn) > 0 else None

        # Cycle-level average warning lead days (earliest flagged day among cycles with an observed bust)
        mean_lead_days = None
        if yt.ndim >= 3 and yt.shape == yp.shape:
            # axis 0 = cycle N, axis 1 = lead day T (0-indexed -> day 1..T)
            n_cyc, t_dim = yt.shape[0], yt.shape[1]
            lead_hits = []
            for ni in range(n_cyc):
                has_obs = np.any(yt[ni] > 0.5)
                if not has_obs:
                    continue
                flagged_days = [ti + 1 for ti in range(t_dim) if np.any(np.isfinite(yp[ni, ti]) & (yp[ni, ti] >= float(thr)))]
                if flagged_days:
                    lead_hits.append(float(min(flagged_days)))
            if lead_hits:
                mean_lead_days = round(float(np.mean(lead_hits)), 2)

        rows.append(
            {
                "threshold": round(float(thr), 3),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(precision, 4) if precision is not None else None,
                "recall_pod": round(pod, 4) if pod is not None else None,
                "far": round(far, 4) if far is not None else None,
                "csi": round(csi, 4) if csi is not None else None,
                "missed_event_rate": round(missed_rate, 4) if missed_rate is not None else None,
                "mean_earliest_warning_lead_day": mean_lead_days,
            }
        )
    return rows


def block_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    cluster_ids: np.ndarray | None = None,
    n_resamples: int = 200,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute cluster/block bootstrap CI over cycles or events (never i.i.d. grid cells).

    `y_true` and `y_prob` must have axis 0 representing cycles (`N`). If `cluster_ids`
    is supplied (length `N`), resampling groups cycles belonging to the same weather event.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim < 1:
        raise ValueError(f"Shape mismatch for bootstrap: {yt.shape} vs {yp.shape}")

    n_items = yt.shape[0]
    point = metric_fn(yt, yp)
    if n_items < 2:
        return {
            "unit": "cluster" if cluster_ids is not None else "cycle",
            "n_units": n_items,
            "n_resamples": 0,
            "point": round(float(point), 6) if point is not None and np.isfinite(point) else None,
            "ci_low": None,
            "ci_high": None,
            "ci_level": ci_level,
        }

    if cluster_ids is None:
        groups = [np.array([i], dtype=np.int64) for i in range(n_items)]
        unit_name = "cycle"
    else:
        cids = np.asarray(cluster_ids)
        if cids.shape[0] != n_items:
            raise ValueError(f"cluster_ids length {cids.shape[0]} != N {n_items}")
        uniq = list(dict.fromkeys(cids.tolist()))
        groups = [np.where(cids == u)[0] for u in uniq]
        unit_name = "event_cluster"

    rng = np.random.default_rng(seed)
    n_groups = len(groups)
    vals = []
    for _ in range(n_resamples):
        drawn = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([groups[g] for g in drawn])
        val = metric_fn(yt[idx], yp[idx])
        if val is not None and np.isfinite(val):
            vals.append(float(val))

    if not vals:
        return {
            "unit": unit_name,
            "n_units": n_groups,
            "n_resamples": 0,
            "point": round(float(point), 6) if point is not None and np.isfinite(point) else None,
            "ci_low": None,
            "ci_high": None,
            "ci_level": ci_level,
        }
    alpha = (1.0 - ci_level) / 2.0
    lo = float(np.quantile(vals, alpha))
    hi = float(np.quantile(vals, 1.0 - alpha))
    return {
        "unit": unit_name,
        "n_units": n_groups,
        "n_resamples": len(vals),
        "point": round(float(point), 6) if point is not None and np.isfinite(point) else None,
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "ci_level": ci_level,
    }


def _stratified_sample_indices(
    y_flat: np.ndarray,
    n_cycles: int,
    t_dim: int,
    max_samples: int,
    seed: int,
) -> np.ndarray:
    """Draw reproducible stratified sample balanced across (cycle, lead_day) strata."""
    total = y_flat.size
    if total <= max_samples:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    n_strata = max(n_cycles * t_dim, 1)
    if total % n_strata != 0:
        return np.sort(rng.choice(total, size=max_samples, replace=False))
    per_stratum = total // n_strata
    quota = max(1, max_samples // n_strata)
    picked = []
    for s in range(n_strata):
        start = s * per_stratum
        k = min(quota, per_stratum)
        picked.append(rng.choice(np.arange(start, start + per_stratum, dtype=np.int64), size=k, replace=False))
    idx = np.concatenate(picked)
    if idx.size > max_samples:
        idx = rng.choice(idx, size=max_samples, replace=False)
    return np.sort(idx)


def fit_platt_calibration(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    var_codes: tuple[str, ...] = VAR_CODES,
    bounds: tuple[tuple[float, float], tuple[float, float]] = DEFAULT_PLATT_BOUNDS,
    wide_bounds: tuple[tuple[float, float], tuple[float, float]] = WIDE_PLATT_BOUNDS,
    max_samples: int = 200_000,
    seed: int = 42,
    run_wide_sensitivity: bool = True,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Fit constrained per-variable Platt scaling using reproducible stratified sampling.

    Returns `(platt_params, diagnostics)` where `platt_params` preserves the exact
    `{var: {"a": float, "b": float}}` shape consumed by `PlattCalibrator`, and
    `diagnostics` records optimizer convergence, bound hits, sample method, and
    wider-bound sensitivity (strictly on the calibration split — never test).
    """
    cp = np.asarray(cal_probs, dtype=np.float64)
    cy = np.asarray(cal_labels, dtype=np.float64)
    if cp.shape != cy.shape or cp.ndim != 5:
        raise ValueError(f"Expected matching [N, T, V, H, W] calibration arrays, got {cp.shape} and {cy.shape}")

    n_cyc, t_dim, v_dim, _, _ = cp.shape
    if v_dim != len(var_codes):
        raise ValueError(f"Variable dim {v_dim} != len(var_codes) {len(var_codes)}")

    (a_lo, a_hi), (b_lo, b_hi) = bounds
    params: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, Any] = {
        "sampling": "stratified_by_cycle_and_lead_day",
        "seed": seed,
        "max_samples_per_var": max_samples,
        "bounds": {"a": [a_lo, a_hi], "b": [b_lo, b_hi]},
        "variables": {},
    }

    for vi, vc in enumerate(var_codes):
        pv = np.clip(cp[:, :, vi].ravel(), 1e-6, 1.0 - 1e-6)
        yv = (cy[:, :, vi].ravel() > 0.5).astype(np.float64)
        logits = np.log(pv / (1.0 - pv))

        if not (0.0 < yv.sum() < yv.size):
            params[vc] = {"a": 1.0, "b": 0.0}
            diagnostics["variables"][vc] = {"skipped": True, "reason": "single_class_in_calibration_split"}
            continue

        idx = _stratified_sample_indices(yv, n_cyc, t_dim, max_samples=max_samples, seed=seed + vi)
        lg_s = logits[idx]
        y_s = yv[idx]

        def _fit_with_bounds(bnd: tuple[tuple[float, float], tuple[float, float]]):
            def _obj(ab: np.ndarray) -> float:
                z = np.clip(ab[0] * lg_s + ab[1], -30.0, 30.0)
                return float(np.mean(np.logaddexp(0.0, z) - y_s * z) + 1e-3 * (ab[0] - 1.0) ** 2)

            return scipy_minimize(_obj, x0=np.array([1.0, 0.0]), bounds=[bnd[0], bnd[1]], method="L-BFGS-B")

        res = _fit_with_bounds(bounds)
        a_val, b_val = float(res.x[0]), float(res.x[1])
        params[vc] = {"a": round(a_val, 4), "b": round(b_val, 4)}

        tol = 1e-4
        diag_entry: dict[str, Any] = {
            "sample_count": int(idx.size),
            "sample_positive_rate": round(float(y_s.mean()), 6),
            "optimizer_success": bool(res.success),
            "optimizer_message": str(res.message),
            "iterations": int(res.nit),
            "a": round(a_val, 4),
            "b": round(b_val, 4),
            "a_hit_lower_bound": bool(a_val <= a_lo + tol),
            "a_hit_upper_bound": bool(a_val >= a_hi - tol),
            "b_hit_lower_bound": bool(b_val <= b_lo + tol),
            "b_hit_upper_bound": bool(b_val >= b_hi - tol),
        }

        if run_wide_sensitivity:
            res_w = _fit_with_bounds(wide_bounds)
            diag_entry["wide_bound_sensitivity"] = {
                "bounds": {"a": list(wide_bounds[0]), "b": list(wide_bounds[1])},
                "a": round(float(res_w.x[0]), 4),
                "b": round(float(res_w.x[1]), 4),
                "optimizer_success": bool(res_w.success),
                "a_hit_upper_bound": bool(float(res_w.x[0]) >= wide_bounds[0][1] - tol),
            }

        diagnostics["variables"][vc] = diag_entry

    return params, diagnostics


def evaluate_threshold_sensitivity(
    abs_error_true: np.ndarray,
    prob_pred: np.ndarray,
    thresholds: list[float],
    train_rate_map: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate classification ranking & Brier scores across alternative bust thresholds."""
    ae = np.asarray(abs_error_true, dtype=np.float64)
    yp = np.asarray(prob_pred, dtype=np.float64)
    rows = []
    for thr in thresholds:
        yb = (ae > float(thr)).astype(np.float64)
        ref = train_rate_map.get(str(thr)) if train_rate_map else None
        sc = score_classification(yb, yp, train_climatology_rate=ref)
        rows.append({"threshold": float(thr), **sc})
    return rows


def select_optimal_thresholds(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    var_codes: tuple[str, ...] = VAR_CODES,
    candidates: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(14)),
) -> dict[str, dict[str, Any]]:
    """Choose per-variable alert thresholds strictly on the calibration split maximizing CSI."""
    cp = np.asarray(cal_probs, dtype=np.float64)
    cy = np.asarray(cal_labels, dtype=np.float64)
    if cp.shape != cy.shape or cp.ndim != 5:
        raise ValueError(f"Expected matching [N, T, V, H, W] arrays, got {cp.shape} and {cy.shape}")

    out: dict[str, dict[str, Any]] = {}
    for vi, vc in enumerate(var_codes):
        yt = (cy[:, :, vi].ravel() > 0.5)
        yp = np.clip(cp[:, :, vi].ravel(), 0.0, 1.0)
        best_thr = 0.35
        best_csi = -1.0
        best_stats: dict[str, Any] = {}
        for thr in candidates:
            pp = yp >= float(thr)
            tp = int((pp & yt).sum())
            fp = int((pp & ~yt).sum())
            fn = int((~pp & yt).sum())
            denom = tp + fp + fn
            csi = float(tp / denom) if denom > 0 else 0.0
            if csi > best_csi:
                best_csi = csi
                best_thr = float(thr)
                best_stats = {
                    "threshold": best_thr,
                    "csi": round(csi, 4),
                    "precision": round(float(tp / max(tp + fp, 1)), 4),
                    "pod_recall": round(float(tp / max(tp + fn, 1)), 4),
                    "far": round(float(fp / max(tp + fp, 1)), 4),
                    "selected_on": "calibration_split_max_csi",
                }
        out[vc] = best_stats
    return out


def fit_gefs_meta_blender(
    cal_probs: np.ndarray,
    cal_gefs: list[np.ndarray | None],
    cal_labels: np.ndarray,
    var_codes: tuple[str, ...] = VAR_CODES,
    max_samples: int = 150_000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Fit per-variable logistic meta-blender on `[logit(p_bust), gefs_spread, lead_day_norm]`.

    Fit strictly on the dedicated calibration split. Variables without sufficient
    finite GEFS spread coverage or positive labels are flagged `enabled: False`
    so inference falls back seamlessly to calibrated BustNet alone.
    """
    from sklearn.linear_model import LogisticRegression

    cp = np.asarray(cal_probs, dtype=np.float64)
    cy = np.asarray(cal_labels, dtype=np.float64)
    n_cyc, t_dim, v_dim, _, _ = cp.shape
    lead_norm = np.linspace(0.1, 1.0, t_dim, dtype=np.float64).reshape(t_dim, 1, 1)
    valid_idxs = [i for i, g in enumerate(cal_gefs) if g is not None]

    blender: dict[str, dict[str, Any]] = {}
    for vi, vc in enumerate(var_codes):
        if not valid_idxs:
            blender[vc] = {"enabled": False, "reason": "no_gefs_spread_in_calibration_split"}
            continue
        logits_l, spr_l, lead_l, y_l = [], [], [], []
        for i in valid_idxs:
            g = np.asarray(cal_gefs[i][:, vi], dtype=np.float64)
            p = np.clip(cp[i, :, vi], 1e-6, 1.0 - 1e-6)
            lg = np.log(p / (1.0 - p))
            ld = np.broadcast_to(lead_norm, p.shape)
            y = (cy[i, :, vi] > 0.5).astype(np.float64)
            ok = np.isfinite(g) & np.isfinite(lg) & np.isfinite(y)
            if ok.any():
                logits_l.append(lg[ok].ravel())
                spr_l.append(g[ok].ravel())
                lead_l.append(ld[ok].ravel())
                y_l.append(y[ok].ravel())
        if not y_l:
            blender[vc] = {"enabled": False, "reason": "no_finite_gefs_cells"}
            continue

        x_lg = np.concatenate(logits_l)
        x_sp = np.concatenate(spr_l)
        x_ld = np.concatenate(lead_l)
        y_all = np.concatenate(y_l)

        if np.std(x_sp) < 1e-8 or y_all.sum() < 10 or (y_all.size - y_all.sum()) < 10:
            blender[vc] = {"enabled": False, "reason": "degenerate_spread_or_single_class"}
            continue

        rng = np.random.default_rng(seed + vi)
        if y_all.size > max_samples:
            sel = rng.choice(y_all.size, size=max_samples, replace=False)
            x_lg, x_sp, x_ld, y_all = x_lg[sel], x_sp[sel], x_ld[sel], y_all[sel]

        if y_all.sum() < 5 or (y_all.size - y_all.sum()) < 5:
            blender[vc] = {"enabled": False, "reason": "insufficient_positives_after_sampling"}
            continue

        sp_mu = float(np.mean(x_sp))
        sp_sd = float(max(np.std(x_sp), 1e-6))
        X_mat = np.column_stack([x_lg, (x_sp - sp_mu) / sp_sd, x_ld])
        lr = LogisticRegression(C=1.0, max_iter=300)
        lr.fit(X_mat, y_all)
        coef = lr.coef_[0]
        blender[vc] = {
            "enabled": True,
            "w_logit_bust": round(float(coef[0]), 5),
            "w_gefs_spread_z": round(float(coef[1]), 5),
            "w_lead_norm": round(float(coef[2]), 5),
            "intercept": round(float(lr.intercept_[0]), 5),
            "spread_mean": round(sp_mu, 6),
            "spread_std": round(sp_sd, 6),
            "sample_count": int(y_all.size),
        }
    return blender


def apply_gefs_meta_blender(
    probs: np.ndarray,
    gefs_list: list[np.ndarray | None],
    blender: dict[str, dict[str, Any]],
    var_codes: tuple[str, ...] = VAR_CODES,
) -> np.ndarray:
    """Apply fitted meta-blender with seamless BustNet-only fallback on missing GEFS cells."""
    out = np.asarray(probs, dtype=np.float32).copy()
    n_cyc, t_dim, v_dim, _, _ = out.shape
    lead_norm = np.linspace(0.1, 1.0, t_dim, dtype=np.float64).reshape(t_dim, 1, 1)

    for vi, vc in enumerate(var_codes):
        cfg = blender.get(vc) or {}
        if not cfg.get("enabled"):
            continue
        w_lg = float(cfg["w_logit_bust"])
        w_sp = float(cfg["w_gefs_spread_z"])
        w_ld = float(cfg["w_lead_norm"])
        b0 = float(cfg["intercept"])
        mu = float(cfg["spread_mean"])
        sd = max(float(cfg["spread_std"]), 1e-6)
        for i in range(n_cyc):
            if gefs_list[i] is None:
                continue
            g = np.asarray(gefs_list[i][:, vi], dtype=np.float64)
            ok = np.isfinite(g)
            if not ok.any():
                continue
            p = np.clip(out[i, :, vi].astype(np.float64), 1e-6, 1.0 - 1e-6)
            lg = np.log(p / (1.0 - p))
            ld = np.broadcast_to(lead_norm, p.shape)
            z = np.clip(w_lg * lg + w_sp * ((g - mu) / sd) + w_ld * ld + b0, -30.0, 30.0)
            blended = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
            out[i, :, vi] = np.where(ok, blended, out[i, :, vi])
    return np.clip(out, 0.0, 1.0).astype(np.float32)
