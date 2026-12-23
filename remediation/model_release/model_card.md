# AETHER-BUST Model Card — BustNet V2 (Frozen Baseline)

## Summary
- **Model:** BustNet (U-Net encoder/decoder + ConvLSTM + 8-head causal TemporalSelfAttention, `13,279,048` params)
- **Input Tensor:** `[B, 10, 10, 128, 128]` float32 (`c10_v1`, India 0.25° domain, 10 daily lead steps, 12Z initialization)
- **Outputs:** Multi-task bust probability and error magnitude for `t2m`, `tp`, `z500`, `ws850`
- **Training Pipeline:** `scripts/marimo_real_training.py` (Cloud Molab real-data run: `230` train / `56` val / `64` held-out 2023 test cycles)
- **Target Definition:** **GFS-vs-ERA5 verification discrepancy** (ERA5 reanalysis reference, not exact point-station ground truth)

## Reported Held-Out 2023 Benchmark (`eval_2023_report.json`, 64 cycles)
| Variable | BustNet Calibrated PR-AUC | BustNet AUROC | BustNet BSS | GEFS Spread Logistic PR-AUC | Notes |
|---|---|---|---|---|---|
| `t2m` (> 3 K) | `0.5320` | `0.8259` | `+0.2274` | `0.3996` | Platt `a=2.5` hit upper bound |
| `tp` (> 20 mm/24h) | `0.5014` | `0.8962` | `+0.2890` | `0.2775` | Platt `a=2.5` hit upper bound; pending V3 re-run w/ strict GRIB stepRange & no zero-fill |
| `z500` (> 60 gpm) | `0.1427` | `0.8211` | `+0.0033` | **`0.3028`** | **Underperforms GEFS** (rare ~1.46% base rate) |
| `ws850` (> 5 m/s) | `0.3697` | `0.7944` | `+0.1310` | `0.1115` | Platt `a=2.5` hit upper bound; GEFS comparator matched base rate (AUROC 0.50) |

## Known Limitations & Evidence Gaps
1. **Binary Weights Not in Git:** `.pt` and `.onnx` files are excluded by `.gitignore`. Verify local/release copies using `python scripts/verify_model_artifacts.py`.
2. **Cloud-Only V2 Logs:** `train_history.json`, `processed_corpus/manifest.json`, and epochs 1–20 remained in ephemeral Cloud Molab storage. Fixed in `marimo_real_training.py` (Phase 5) for V3.
3. **Platt Upper-Bound Hits:** Three of four variables (`t2m`, `tp`, `ws850`) hit `a=2.5` during V2 Platt optimization; Phase 4/6 adds wider-bound sensitivity checks on a dedicated calibration split.
4. **Channel Naming:** `z500_anom` is currently a fixed offset (`z500 - 5820.0`, semantic name `z500_offset_5820`), not a seasonal climatological anomaly.
5. **Cycle Hour:** Model trained on 12Z runs only; live GFS sync is restricted to `12Z` by default (`RESTRICT_TO_TRAINED_CYCLE_HOUR=true`).
6. **Explainability:** Integrated Gradients / Grad-CAM attribute model output sensitivity to input features; they do not establish physical atmospheric causality.
7. **Evaluation Scope:** Event-focused 2023 cycles (cyclones + peak monsoon), not yet supplemented with a continuous-year ordinary-weather benchmark.

## Safe Loading Contract
- Backend loads checkpoints with `torch.load(..., map_location=device, weights_only=True)` and `strict=True`.
- Optional `MODEL_EXPECTED_SHA256` enforces exact SHA-256 verification before loading.
- Inside Docker, use explicit container paths: `MODEL_WEIGHTS_PATH=/app/app/ml/weights/bustnet_real_best.pt`.
