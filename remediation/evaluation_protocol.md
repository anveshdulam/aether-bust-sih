# Phase 4 — Evaluation & Benchmarking Protocol (`EVAL-01` to `EVAL-08`)

This document specifies the canonical evaluation protocol implemented in `backend/app/ml/evaluation.py`, wired into `scripts/evaluate_model.py` and mirrored in `scripts/marimo_real_training.py`.

## 1. Fixed Operational Brier Skill Score (BSS) Reference
- Operational `bss` compares forecast Brier score against the **fixed training-split climatology rate** $p_{\text{train}}$:
  $$\text{BS}_{\text{ref}} = \frac{1}{M}\sum_{i=1}^{M} (y_i - p_{\text{train}})^2, \qquad \text{BSS} = 1 - \frac{\text{BS}}{\text{BS}_{\text{ref}}}$$
- Test-period oracle climatology (`bss_oracle_test`, using $p_{\text{test}}$) is reported **separately** for diagnostic context only and never substitutes for the operational reference.

## 2. Stratified Calibration Diagnostics
- Pooled reliability diagrams can hide miscalibration of rare targets (e.g., `z500`).
- Every report records:
  - Per-variable reliability diagrams (`t2m`, `tp`, `z500`, `ws850`) with 10 uniform bins, **ECE**, **Brier score**, and logistic recalibration **slope & intercept**.
  - Per-`(variable, lead_day)` reliability summaries for forecast days 1–10.
  - Pooled reliability marked explicitly as `pooled_diagnostic_only`.

## 3. Block / Event-Cluster Bootstrap Confidence Intervals
- Grid cells, forecast lead days, and adjacent cyclone cycles are spatially and temporally correlated.
- Reported sample counts distinguish **independent cycles / weather-event clusters** from total grid-cell predictions.
- 95% confidence intervals for PR-AUC, Brier score, and BSS are computed via **cycle-level (or event-cluster) bootstrap resampling** with replacement — never by flattening grid cells as i.i.d. observations.

## 4. Error-Magnitude Regression Evaluation
- BustNet's regression head (`Ye_hat`) is evaluated separately from the bust-probability head:
  - `MAE`, `RMSE`, `Bias` (`mean(pred - true)`), `Pearson r`, and `Spearman r`.
  - Stratified metrics for `bust` vs `non_bust` grid cells and per lead day (days 1–10).

## 5. Operational Contingency & Warning Lead-Time Metrics
- At predeclared risk thresholds (`0.20`, `0.35`, `0.50`, `0.70`), reports:
  - `precision`, `recall_pod`, `far` (false-alarm ratio), `csi` (critical success index), `missed_event_rate`, contingency counts (`tp`, `fp`, `fn`, `tn`), and `mean_earliest_warning_lead_day`.

## 6. Threshold Sensitivity Analysis
- Primary benchmark thresholds remain anchored to `target_schema.json` (`t2m: 3.0 K`, `tp: 20.0 mm/24h`, `z500: 60.0 gpm`, `ws850: 5.0 m/s`).
- Alternative thresholds from `sensitivity_thresholds` are evaluated and reported alongside the primary metrics.

## 7. Reproducible Stratified Platt Calibration & Observed V2 Bound Hits
- Replaces systematic `[::8]` stride subsampling with reproducible **stratified random sampling by `(cycle, lead_day)`**.
- Records optimizer `success`, `message`, `iterations`, and lower/upper bound hits.
- Runs an optional wider-bound sensitivity check (`a in [0.05, 6.0]`) strictly on the calibration split (never touching test data).
- **Documented V2 Finding (from frozen `calibration.json`):** Three of four V2 Platt scale parameters hit the upper optimization bound `a = 2.5`: `t2m (a=2.5, b=-1.3087)`, `tp (a=2.5, b=-2.8986)`, `ws850 (a=2.5, b=-2.3945)`; only `z500 (a=1.6797, b=-4.3449)` stayed interior. BustNet V3 recalibration (Phase 6) will run on the dedicated `calibration` split with full convergence and wider-bound diagnostics logged.

## 8. GEFS Comparison Honesty
- Any GEFS spread comparator must share identical cycles, valid times, domain grid, and finite-value masks.
- In V2 (`eval_2023_report.json`), `z500` BustNet (`PR-AUC 0.1427`, `BSS +0.0033`) **underperformed** GEFS Spread Logistic (`PR-AUC 0.3028`, `BSS +0.1124`). This gap is explicitly preserved and tracked for V3 investigation — never concealed.
- In V2, GEFS `ws850` spread logistic matched the base rate (`PR-AUC 0.1115`, `AUROC 0.5`), indicating no meaningful discrimination from that comparator.
