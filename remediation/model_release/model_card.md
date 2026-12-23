# AETHER-BUST Model Card — BustNet V3 (Active Verified Release)

## Summary
- **Model:** BustNet (U-Net encoder/decoder + ConvLSTM + 8-head causal TemporalSelfAttention, `13,279,048` params)
- **Training Run:** `scripts/marimo_real_training.py` @ commit `607dae9` (Cloud Molab `NVIDIA RTX PRO 6000 Blackwell`, `torch 2.11.0+cu130`, `bfloat16`, `346.7s`, 30 epochs, best Macro Val PR-AUC **`0.3729`** at epoch 22)
- **Data & Splits (`remediation/v3_release/manifest.json`):** `preprocessing_version="v3.0"`, `feature_schema_version="c10_v1"`, `target_schema_version="v4_gfs_era5_v1"`, `cycle_hour=12`.
  - **`train`: `229`**, **`val`: `36`**, **`calibration`: `32`**, **`test`: `64`** (`361` ready; **`5`** transient NOAA S3/truncated GRIB cycles rejected cleanly with zero silent fill).
  - Full 30-epoch history tracked at `remediation/v3_release/train_history.json`.
- **Target Definition:** **GFS-vs-ERA5 verification discrepancy** at 0.25° resolution (reanalysis reference, not exact point-station ground truth).

## Held-Out 2023 Benchmark (`eval_2023_report.json`, 64 Cycles, Fixed Train-Ref BSS)
| Variable | V3 Cal. PR-AUC | V2 PR-AUC | V3 AUROC | V3 Brier | V3 BSS (train-ref) | GEFS Spread PR-AUC | V3 Per-Var ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t2m` (> 3 K) | `0.5305` | `0.5320` | **`0.8279`** | `0.1361` | **`+0.2275`** | `0.3996` | `0.0409` |
| `tp` (> 20 mm/24h) | `0.4989` | `0.5014` | **`0.8966`** | `0.0389` | `+0.2687` | `0.2775` | `0.0166` |
| `ws850` (> 5 m/s) | **`0.3920`** | `0.3697` | `0.7942` | `0.0869` | `+0.1247` | `0.1115` | `0.0373` |
| `z500` (> 60 gpm) | `0.0976` | `0.1427` | **`0.8309`** | **`0.0142`** | **`+0.0185`** | **`0.3028`** | `0.0057` |

*Pooled ECE (diagnostic only): `0.0180`.*

## Error-Magnitude Regression Head (`Ye_hat` vs `|GFS - ERA5|`)
| Variable | MAE | RMSE | Bias (`pred - true`) |
|---|---:|---:|---:|
| `t2m` (K) | `1.3603` | `1.8608` | `+0.6820` |
| `tp` (mm/24h) | `4.3962` | `10.8668` | `-1.8245` |
| `z500` (gpm) | `10.1015` | `16.3253` | `-9.5070` |
| `ws850` (m/s) | `1.7701` | `2.4346` | `+0.3715` |

## Operational Metrics at `p >= 0.50`
| Variable | Precision | POD / Recall | FAR | CSI |
|---|---:|---:|---:|---:|
| `t2m` | `0.5922` | `0.2774` | `0.4078` | `0.2329` |
| `tp` | `0.7200` | `0.2118` | `0.2800` | `0.1957` |
| `ws850` | `0.8062` | `0.0326` | `0.1938` | `0.0324` |
| `z500` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |

## ONNX Runtime CPU Parity (`bustnet.onnx`, `53.79 MB`)
- PyTorch CPU median: `877.3 ms` | ONNX Runtime CPU median: **`633.8 ms`**
- Max absolute difference: `bust=1.25e-06`, `error=3.53e-05`

## Honest Limitations
1. **`z500` vs GEFS:** BustNet V3 (`PR-AUC 0.0976`, `AUROC 0.8309`, `BSS +0.0185`) still **underperforms GEFS Spread Logistic** (`PR-AUC 0.3028`, `AUROC 0.9683`, `BSS +0.1255`) and issues 0 warnings at `p >= 0.50` on the rare `1.46%` `z500` bust class.
2. **Platt Upper-Bound Hits:** On the dedicated 32-cycle calibration split (200k stratified samples/var, all converged `PGTOL`), `t2m` (`wide=2.5273`), `tp` (`wide=2.5773`), and `ws850` (`wide=2.9925`) hit `a=2.5`; only `z500` (`a=2.1777`) stayed interior.
3. **Channel Naming & Cycle Hour:** `z500_anom` is currently `z500 - 5820.0` (`z500_offset_5820`); model trained on `12Z` cycles only (`RESTRICT_TO_TRAINED_CYCLE_HOUR=true`).
4. **Binary Weights Not in Git:** `.pt` and `.onnx` are excluded by `.gitignore` (verify local/release copies via `python scripts/verify_model_artifacts.py`).
5. **Non-Causal Explainability:** IG/Grad-CAM measure model input sensitivity, not physical causality.
6. **Frozen V2 Archive:** Previous V2 hashes remain preserved in `remediation/v2_baseline/`.
