# AETHER-BUST — Held-Out 2023 Evaluation & Ablation Report (BustNet V3.1)

This document summarizes the verified evaluation outputs stored in:
- `remediation/v3_1_ablation_a/` (**promoted release**, `922` ready cycles, `alpha_cap=0.96, z500_w=0.25`)
- `remediation/v3_1_ablation_b/` (archived ablation, `930` ready cycles, `alpha_cap=0.992, z500_w=0.45`)
- `remediation/v3_release/` (previous V3 baseline, `361` ready cycles)
- `remediation/v2_baseline/` (frozen V2 archive)

## Target Definition & Scope
- **Target:** `|GFS - ERA5|` verification discrepancy at `0.25°` (`128 × 128`, India domain `6°N–37.75°N`, `68°E–99.75°E`), lead days **1–10**, `12Z` initialization cycles only.
- ERA5 is a global reanalysis reference, **not** point-station rain-gauge ground truth.
- The `335` continuous 2023 test cycles are **not** `335 × 10 × 128 × 128 × 4` independent samples; uncertainty below uses **cycle-level block bootstrap** (`1,400`-bin exact sufficient-stat histogram bootstrap).

## 1. 335 Accepted Historical `12Z` Evaluation Cycles Spanning 2023 (Recipe A — Promoted)
| Variable | Cal. PR-AUC | Cal. 95% CI | Hybrid (BustNet + GEFS) PR-AUC | Hybrid 95% CI | GEFS Spread PR-AUC | Cal. BSS (95% CI) | Hybrid BSS (95% CI) | Per-Var ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`t2m`** (> 3 K) | `0.5845` | `[0.5762, 0.5922]` | **`0.5848`** | `[0.5775, 0.5923]` | `0.3953` | `+0.2676` (`[0.2625, 0.2726]`) | **`+0.2683`** (`[0.2631, 0.2740]`) | `0.0260` |
| **`tp`** (> 20 mm/24h) | **`0.5030`** | `[0.4940, 0.5109]` | `0.5020` | `[0.4923, 0.5116]` | `0.2292` | **`+0.3023`** (`[0.2962, 0.3078]`) | `+0.3008` (`[0.2943, 0.3094]`) | **`0.0042`** |
| **`ws850`** (> 5 m/s) | **`0.3760`** | `[0.3630, 0.3899]` | `0.3760` *(BustNet-only)* | `[0.3598, 0.3887]` | *(no GEFS row)* | **`+0.1614`** (`[0.1550, 0.1682]`) | `+0.1614` (`[0.1544, 0.1668]`) | `0.0232` |
| **`z500`** (> 60 gpm) | `0.0895` | `[0.0709, 0.1126]` | **`0.2269`** | `[0.1614, 0.3091]` | `0.2165` | `-0.0318` (`[-0.0681, 0.0007]`) | **`+0.0647`** (`[-0.0570, 0.1606]`) | **`0.0028`** |

*Note on uncertainty & scope: `block_bootstrap_95ci` uses `200` cycle-level resamples (preliminary tail stability for rare `0.94%` `z500` busts; event-clustered `2,000+` resamples are planned). The wide `z500` bootstrap CIs (`[-0.057, +0.161]` BSS on Hybrid) mean point differences between `0.2269` Hybrid and `0.2165` GEFS spread should **not** be overstated as statistically guaranteed superiority.*

## 2. V3.1 Training Recipe Comparison (`A` vs `B` vs `V3`, `64`-Cycle Focused Extreme-Weather Subset)
*Terminology note: these `64` adjacent cycles come from five seasonal/extreme-weather date windows (three cyclones, peak monsoon, winter WD) — **not** `64` independent storms. Because Recipes A and B changed multiple parameters (`alpha_cap`, `z500_w`, effective per-variable weights) **and** accepted cycle membership (`478` vs `485` train; `335` vs `336` test), and candidate selection compared 2023 results, this is a **training-recipe comparison** (with 2023 development-selection disclosure), not a single-variable isolated ablation.*
| Variable | V3 Cal | V3.1-A Cal / Hyb | V3.1-B Cal / Hyb | GEFS Spread |
|---|---:|---:|---:|---:|
| `t2m` | `0.5305` | **`0.5713` / `0.5717`** | `0.5444` / `0.5450` | `0.3981` |
| `tp` | `0.4989` | **`0.5319` / `0.5350`** | `0.5187` / `0.5244` | `0.2738` |
| `ws850` | `0.3920` | `0.3967` / `0.3967` | **`0.4021` / `0.4021`** | *(no GEFS row)* |
| `z500` | `0.0976` | `0.1514` / `0.3262` | **`0.2028` / `0.3464`** | `0.3052` |

### Fit Diagnosis (Why A Was Promoted)
- **Ablation A (saved Ep 24):** `train_loss=0.3417` vs `val_loss=0.3967` (`gap=+0.055`). `Val PR 0.4345 → 64-ev Test 0.4128 (-0.022)`, `335-cont Test 0.3882 (-0.046)`. Best overall year-round Macro PR (`0.4224` Hyb vs B's `0.4115`), all 4 extreme-weather case studies, and lower `t2m`/`tp`/`ws850` MAE/RMSE.
- **Ablation B (saved Ep 18):** `train_loss=0.4215` vs `val_loss=0.4093` (`gap=-0.012`). A noisy `z500` validation spike (`Ep 15: 0.162 → Ep 18: 0.332 → Ep 24: 0.134`) triggered checkpoint save 9 epochs before `min val_loss` (`Ep 27: 0.3989`), leaving `t2m`/`tp`/`ws850` slightly under-converged (`Val→336-cont z500` drop `-0.218`).

## 3. Error-Magnitude Regression Head (`335` Continuous Cycles, Ablation A)
| Variable (Bust Threshold) | MAE | RMSE | Bias (`pred - true`) |
|---|---:|---:|---:|
| `t2m` (`3.0 K`) | `1.4359 K` | `1.9194 K` | `+0.9113 K` |
| `tp` (`20.0 mm/24h`) | `4.2750 mm` | `8.4369 mm` | `+1.5262 mm` |
| `z500` (`60.0 gpm`) | `8.6741 gpm` | `13.8092 gpm` | `-6.2360 gpm` |
| `ws850` (`5.0 m/s`) | `2.1222 m/s` | `2.7012 m/s` | `+1.5321 m/s` |

*Open evaluation gap: Pearson/Spearman correlation, separate bust-only vs non-bust MAE, and train-mean/lead-time MAE baseline comparisons are not yet computed in `eval_2023_report.json`. Also note: `compute_operational_metrics()` warning lead-time is cycle-level and does not yet enforce spatial overlap between flagged and observed bust cells; `GEFS` logistic sampling uses `[::16]` stride rather than stratified sampling.*

## 4. Operational Alert Thresholds (Cal-Split Max CSI, Ablation A)
| Variable | Threshold | Precision | POD / Recall | FAR (`1 - Prec`) | CSI | High-Conf `@0.70` Prec / POD |
|---|---:|---:|---:|---:|---:|---:|
| `t2m` | `0.30` | `53.53%` | `78.49%` | `46.47%` | `0.4668` | `76.37%` / `11.73%` |
| `tp` | `0.20` | `49.84%` | `51.30%` | `50.16%` | `0.3383` | `87.69%` / `14.65%` |
| `ws850` | `0.15` | `30.78%` | `51.43%` | `69.22%` | `0.2384` | `63.89%` / `2.15%` |
| `z500` | `0.10` | `26.56%` | `16.23%` | `73.44%` | `0.1120` | `22.16%` / `2.08%` |

## 5. Reproducibility Notes
- **Serving vs Training environments:** `backend/requirements.txt` pins the serving stack (`torch==2.3.1`, `numpy==1.26.4`); `requirements-training.txt` documents the Cloud Molab training stack (`torch 2.11.0+cu130`, `numpy 2.4.6`). Checkpoints are bare `state_dict` tensors (`weights_only=True` compatible) parity-checked on CPU (`bust max |diff| = 2.26e-06`, `error = 1.47e-04`, ONNX RT median `627.4 ms` vs PyTorch `843.4 ms`).
- **Machine-specific paths:** Historical `manifest.json` files record original Cloud Molab paths (`/marimo/aether_phase1_workspace/...`) for provenance; relative cycle IDs and NOAA S3/ARCO-ERA5 dates identify the underlying public inputs.
- **Runtime blending:** Live backend inference currently runs standalone BustNet; the offline GEFS + lead-day meta-blender evaluated above is planned for optional runtime integration.
