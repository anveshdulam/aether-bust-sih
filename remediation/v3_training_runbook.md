# Phase 5 & 6 — BustNet V3 Training & Calibration Runbook

> **Status:** Preparation & reproducibility exports **COMPLETE**. Actual **BustNet V3 GPU training has NOT yet been executed** (requires Cloud Molab / CUDA GPU run). The frozen V2 checkpoint (`c2600788...`) remains the reference baseline until V3 is trained, calibrated, and passes all Phase 4 evaluation gates.

## Canonical Training Paths (Anti-Confusion)
| Script | Purpose | Produces Real NWP Model? |
|---|---|---|
| `scripts/marimo_real_training.py` | **Canonical real-data V3 pipeline** (NOAA GFS + ERA5 + GEFS, 4-way purged splits, strict Phase 1–4 guards) | **YES** |
| `scripts/train_bustnet.py` | **SYNTHETIC DEMO / smoke-test only** (prints explicit warning banner) | **NO** |
| `scripts/evaluate_model.py` | Canonical CLI evaluator using `app.ml.evaluation` | Evaluates checkpoints |

## Phase 5 — Cloud Molab V3 GPU Execution Checklist
1. Open `scripts/marimo_real_training.py` in Cloud Molab (GPU runtime, `cuda:0`).
2. Select `corpus_mode = "focused"` (`230 / 36 / 36 / 64` train/val/calibration/test) or `"full"` (`487 / 78 / 36 / 340`).
   - Verify all 4 splits are non-empty and satisfy `>= 10d` temporal purge gap.
   - Verify `cycle_manifest.json` uses `preprocessing_version="v3.0"`, `feature_schema_version="c10_v1"`, `target_schema_version="v4_gfs_era5_v1"`, `cycle_hour=12`.
3. Run **Step 2 — Train BustNet on GPU** (preserving `U-Net + ConvLSTM + TemporalSelfAttention` architecture unchanged).
   - Verify `train_history.json` includes `best_ckpt_sha256`, `split_counts`, `train_base_rates`, `alpha_vec`, `torch_version`, `numpy_version`, and all epochs `1..E`.
4. **Mandatory Export — Download ALL 5 artifacts** from the UI buttons (do not leave any in ephemeral cloud storage):
   - `bustnet_real_best.pt`
   - `calibration.json` (with `diagnostics`)
   - `eval_2023_report.json`
   - `train_history.json`
   - `manifest.json` (processed corpus manifest)

## Phase 5 — Z500 Underperformance Investigation Plan
- In V2 (`eval_2023_report.json`), `z500` BustNet (`PR-AUC 0.1427`, `AUROC 0.8211`, `BSS +0.0033`) **underperformed** GEFS Spread Logistic (`PR-AUC 0.3028`, `AUROC 0.9683`, `BSS +0.1124`).
- Planned controlled ablations (only after clean V3 baseline completes):
  1. Inspect `z500` positive-class frequency across train/val/calibration/test (especially winter Western Disturbances).
  2. Compare focal `alpha_v` cap vs un-capped inverse-frequency weighting for rare `z500` (~1.5%).
  3. Verify GEFS `z500` spread predictor uses identical valid times, domain grid, and finite mask.
  4. Test true day-of-year `z500` climatological anomaly only as a separate versioned schema (`c10_v2`) if baseline ablations remain weak.

## Phase 6 — Calibration & Independent Validation Gates
- Fit Platt scaling **strictly on the dedicated `calibration` split** (never `train`, never `val` used for early stopping, never `test`).
- Use reproducible `(cycle, lead_day)` stratified sampling (`seed=42`, `max_samples=200_000`).
- Record `optimizer_success`, `iterations`, `a_hit_upper_bound`, `a_hit_lower_bound`, and compare standard `a in [0.05, 2.5]` against wide-bound sensitivity `a in [0.05, 6.0]`.
- Acceptance gates before promoting V3 over frozen V2:
  1. Calibrated Brier score improves over raw BustNet on every variable.
  2. Per-variable ECE and calibration slope/intercept reported (never pooled-only).
  3. Operational BSS computed against fixed train-split climatology (`reference_source="train_climatology"`).
  4. Error-magnitude regression metrics (`MAE`, `RMSE`, `bias`, `Pearson r`, `Spearman r`) reported.
  5. Cycle-level 95% block bootstrap CIs reported alongside point estimates.
