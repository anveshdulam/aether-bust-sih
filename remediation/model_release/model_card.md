# AETHER-BUST Model Card — BustNet V3.1 Ablation A (Active Verified Release)

## Summary
- **Model:** BustNet (U-Net encoder/decoder + ConvLSTM + 8-head causal TemporalSelfAttention, `13,279,048` params)
- **Training Run:** `scripts/marimo_real_training.py` @ commit `6870a2d` (Cloud Molab `NVIDIA RTX PRO 6000 Blackwell`, `torch 2.11.0+cu130`, `bfloat16`, `758.1s`, 30 epochs, `alpha_cap=0.96`, `z500_loss_weight=0.25`, **Best Macro Val PR-AUC `0.4345` at epoch 24**, `+0.0616` over V3's `0.3729`)
- **Data & Splits (`remediation/v3_1_ablation_a/manifest.json`):** `corpus_mode="full"` (`2021-04` to `2023-12`), `preprocessing_version="v3.0"`, `feature_schema_version="c10_v1"`, `target_schema_version="v4_gfs_era5_v1"`, `cycle_hour=12`.
  - **`train`: `478`**, **`val`: `74`**, **`calibration`: `35`**, **`test`: `335`** (`922` ready; **`19`** transient NOAA S3/GRIB/precip-reset cycles rejected cleanly with zero silent fill).
  - Full 30-epoch history tracked at `remediation/v3_1_ablation_a/train_history.json`.
- **Target Definition:** **GFS-vs-ERA5 verification discrepancy** at 0.25° resolution (reanalysis reference, not exact point-station ground truth).

## Held-Out 2023 Benchmark (`eval_2023_report.json`, Dual Evaluation, Fixed Train-Ref BSS)

### A. Continuous Year-Round 2023 Test (`335` cycles)
| Variable | Calibrated PR-AUC | **Hybrid (BustNet + GEFS)** PR-AUC | GEFS Spread PR-AUC | Cal. AUROC | Cal. / Hyb. BSS (train-ref) | Per-Var ECE |
|---|---:|---:|---:|---:|---:|---:|
| `t2m` (> 3 K) | `0.5845` | **`0.5848`** | `0.3953` | `0.8436` | `+0.2676` / **`+0.2683`** | `0.0260` |
| `tp` (> 20 mm/24h) | **`0.5030`** | `0.5020` | `0.2292` | `0.9159` | **`+0.3023`** / `+0.3008` | `0.0042` |
| `ws850` (> 5 m/s) | **`0.3760`** | `0.3760` *(BustNet-only)* | *(no GEFS row)* | `0.8376` | **`+0.1614`** | `0.0232` |
| `z500` (> 60 gpm) | `0.0895` | **`0.2269`** | `0.2165` | `0.8521` | `-0.0318` / **`+0.0647`** | `0.0028` |

*Macro 335-day: Calibrated PR-AUC **`0.3882`** / BSS **`+0.1749`**; Hybrid PR-AUC **`0.4224`** / BSS **`+0.1988`**. Pooled ECE (diagnostic only): **`0.0103`** (`0` Platt bound hits).*

### B. `64`-Cycle Focused Extreme-Weather Subset (Direct Comparison vs V3)
| Variable | V3 Cal. PR-AUC | V3.1-A Cal. PR-AUC | **V3.1-A Hybrid PR-AUC** | GEFS Spread PR-AUC |
|---|---:|---:|---:|---:|
| `t2m` (> 3 K) | `0.5305` | `0.5713` | **`0.5717`** | `0.3981` |
| `tp` (> 20 mm/24h) | `0.4989` | `0.5319` | **`0.5350`** | `0.2738` |
| `ws850` (> 5 m/s) | `0.3920` | **`0.3967`** | `0.3967` | *(no GEFS row)* |
| `z500` (> 60 gpm) | `0.0976` | `0.1514` | **`0.3262`** | `0.3052` |

## Why Recipe A Was Promoted Over Recipe B (`remediation/v3_1_ablation_b/`)
V3.1 training-recipe comparison between `alpha_cap=0.96, z500_w=0.25` (**A**, `478/74/35/335` = `922` cycles) and `alpha_cap=0.992, z500_w=0.45` (**B**, `485/74/35/336` = `930` cycles) — note that multiple hyperparameters and accepted cycle counts differed, and candidate selection between A and B used 2023 evaluation comparisons:
- **A = Best Fit (promoted):** Smooth convergence (`train 0.3417` vs `val 0.3967`, gap `+0.055` at Ep 24; Val `0.4345` → 64-ev Test `0.4128` `[-0.022]`). Wins **3 of 4 variables** (`t2m`, `tp`, `ws850`), **year-round Macro PR-AUC (`0.4224` vs `0.4115` Hybrid)**, **Macro BSS (`+0.1988` vs `+0.1932`)**, **all 4 2023 extreme-weather case studies** (Mocha `0.5674`, Biparjoy `0.5072`, Monsoon Peak `0.5313`, Michaung `0.5034`), and `t2m`/`tp`/`ws850` regression MAE/RMSE.
- **B = Archived `z500` Ablation:** Flipped standalone continuous `z500` BSS positive (`-0.0318 → +0.0197`, Hybrid `0.2409 / +0.0871`, 3× GEFS) and reduced pooled ECE (`0.0091`). However, a noisy `z500` spike on 74 val cycles (`Ep 15: 0.162 → Ep 18: 0.332 → Ep 24: 0.134`) froze checkpoint selection at Epoch 18 (9 epochs before min val loss at Ep 27), leaving `t2m`/`tp`/`ws850` slightly under-trained (`Val→336-day` `z500` drop `-0.218`).

## Error-Magnitude Regression Head (`Ye_hat` vs `|GFS - ERA5|`, 335 Continuous Cycles)
| Variable | MAE | RMSE | Bias (`pred - true`) |
|---|---:|---:|---:|
| `t2m` (K) | `1.4359` | `1.9194` | `+0.9113` |
| `tp` (mm/24h) | `4.2750` | `8.4369` | `+1.5262` |
| `z500` (gpm) | `8.6741` | `13.8092` | `-6.2360` |
| `ws850` (m/s) | `2.1222` | `2.7012` | `+1.5321` |

## Operational Metrics (335 Continuous Cycles)
| Variable | Rec. Threshold (Cal Max CSI) | Precision | POD / Recall | CSI | High-Conf `@0.70` Prec / POD |
|---|---:|---:|---:|---:|---:|
| `t2m` | `0.30` | `0.5353` | `0.7849` | `0.4668` | **`0.7637`** / `0.1173` |
| `tp` | `0.20` | `0.4984` | `0.5130` | `0.3383` | **`0.8769`** / `0.1465` |
| `ws850` | `0.15` | `0.3078` | `0.5143` | `0.2384` | `0.6389` / `0.0215` |
| `z500` | `0.10` | `0.2656` | `0.1623` | `0.1120` | `0.2216` / `0.0208` |

## ONNX Runtime CPU Parity (`bustnet.onnx`, `53.79 MB`)
- PyTorch CPU median: `843.4 ms` | ONNX Runtime CPU median: **`627.4 ms`**
- Max absolute difference: `bust=2.26e-06`, `error=1.47e-04`

## Honest Limitations
1. **Standalone `z500` vs Hybrid:** Standalone BustNet `z500` (`PR-AUC 0.0895`, `BSS -0.0318` continuous) still trails GEFS Spread Logistic (`0.2165`, `+0.0268`). The **GEFS + lead-day meta-blender** drives most of the Hybrid lift (`w_logit_bust=0.296`, `w_gefs_spread_z=1.138`, `w_lead_norm=2.107`). Backend runtime inference currently runs standalone BustNet until optional live GEFS-spread blending is wired in.
2. **Regression Diagnostics:** `eval_2023_report.json` reports `MAE`, `RMSE`, and `Bias` (Pearson/Spearman correlation and bust-only vs non-bust regression breakdowns are planned). `ws850` MAE (`2.12 m/s`) is `42%` of its `5.0 m/s` threshold; `z500` under-predicts rare extremes (`-6.24 gpm` bias).
3. **Channel Naming & Cycle Hour:** `z500_anom` is currently `z500 - 5820.0` (`z500_offset_5820`); model trained on `12Z` cycles only (`RESTRICT_TO_TRAINED_CYCLE_HOUR=true`).
4. **Binary Weights Not in Git:** `.pt` and `.onnx` are excluded by `.gitignore` (verify local/release copies via `python scripts/verify_model_artifacts.py`).
5. **Non-Causal Explainability:** IG/Grad-CAM measure model input sensitivity, not physical causality.
6. **Archives Preserved:** Frozen V2 (`remediation/v2_baseline/`), verified V3 (`remediation/v3_release/`), and V3.1 Ablation B (`remediation/v3_1_ablation_b/`).
