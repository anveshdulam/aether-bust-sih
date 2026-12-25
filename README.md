<div align="center">

# 🌩️ AETHER-BUST
### **Medium-Range NOAA GFS–ERA5 Forecast Discrepancy Estimator (India 0.25°)**

![Problem Statement](https://img.shields.io/badge/SIH26079-Ministry%20of%20Earth%20Sciences-0284c7?style=for-the-badge)
![Model](https://img.shields.io/badge/BustNet%20V3.1-922%20Real%20GFS%20%2B%20ERA5%20Cycles-10b981?style=for-the-badge)
![ONNX](https://img.shields.io/badge/ONNX%20CPU-627.4ms%20%7C%202.26e--6%20Parity-6366f1?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker%20Compose-Healthy%20%26%20Verified-0ea5e9?style=for-the-badge)
![Tests](https://img.shields.io/badge/CI%20Tests-39%20Passing%20%7C%20docker--smoke%20green-22c55e?style=for-the-badge)

[**📄 SIH Pitch Deck**](AETHER-BUST_SIH2026_SMART_AUTOMATION.pdf) · [**📖 Architecture**](PROJECT_CONTEXT.md) · [**📈 Evaluation & CIs**](docs/evaluation.md) · [**🧪 Model Card**](remediation/model_release/model_card.md) · [**🎯 Judge Q&A**](remediation/sih_evidence/judge_qa_and_demo_guide.md)

</div>

---

## ⚡ Quick Jump
[Overview](#-overview) · [Architecture](#-how-aether-bust-works-end-to-end) · [Results](#-real-world-results-bustnet-v31-ablation-a--active-verified-release) · [Setup](#-run-it-locally) · [Status Matrix](#-honest-capability-matrix) · [Judge Q&A](#-tough-questions-judges-ask) · [Remediation Log](#-remediation-history-phases-014--v31)

---

## 🧠 Overview

AETHER-BUST estimates the probability and expected magnitude of large **NOAA GFS–ERA5 verification discrepancies** ("forecast busts") across India (`0.25°`, `128 × 128`) for lead days **1–10**. It does **not** replace numerical weather prediction models; it sits alongside GFS to help forecasters inspect where verification errors are more likely to occur.

| Without AETHER-BUST | With AETHER-BUST |
|---|---|
| Forecasters inspect a single deterministic GFS forecast field. | View calibrated `0%–100%` GFS–ERA5 discrepancy probabilities across Days 1–10. |
| No direct estimate of expected discrepancy size. | Outputs both bust probability and expected error magnitude (`K`, `mm`, `m/s`, `gpm`). |
| Model predictions lack diagnostic context. | Click any grid cell to inspect **model-input attribution** (Grad-CAM / Integrated Gradients — sensitivity, not physical causation). |
| Pulling GRIB2 cycles manually is repetitive. | TopBar **SYNC** (and optional 6h auto-sync) fetches `12Z` NOAA GFS cycles from AWS S3. |

**Intended SIH26079 (MoES) application:** Providing an interpretable discrepancy-risk layer is *intended* to support forecaster situational awareness and help prioritize radar/satellite/nowcasting attention. Official NDMA/IMD emergency dispatch and real-world operational impact have **not** yet been demonstrated.

---

## 📸 Live Operational Console

![AETHER-BUST Operational Console](docs/screenshots/aether_bust_console.png)
*Live AETHER-BUST workstation (Dark Radar theme) showing real auto-synced NOAA GFS cycles over the India `0.25°` domain, calibrated bust probability overlay, 4-tier Forecast Reliability Index (FRI), 10-day lead scrubber, telemetry horizon, XAI driver panel, and docked AETHER Analyst.*

---

## 🗺️ How AETHER-BUST Works (End-to-End)

```mermaid
flowchart LR
    subgraph LIVE["Live Operational Demo Path (Deployed)"]
        A["NOAA AWS S3\nLive 10-Day GFS (12Z)"] --> B["Strict Data Guard\nbinary eccodes stepRange\nexplicit units · no zero-fill"]
        B --> D["BustNet V3.1-A (13.3M)\nU-Net + ConvLSTM\n+ 8-Head Causal Attention"]
        D --> E["Wide Platt Calibration\n(35-cycle split · 0 bound hits)\n+ SHA-256 Verification"]
        E --> F["ONNX Runtime CPU\n627.4 ms / 10-day run\n(2.26e-6 max diff)"]
        F --> G["FastAPI + MongoDB\nReact 18 + Deck.gl Console\nLive/Stale GFS · Draft CAP XML"]
        F --> H["XAI + Grounded Analyst\nCaptum IG (8 steps) + Grad-CAM\nUnified chat_tools Registry"]
    end

    subgraph OFFLINE["Offline Research Evaluation Only"]
        C["Google Cloud ARCO-ERA5\n& NOAA GEFS Spread"] --> M["Offline GEFS + Lead-Day\nMeta-Blender & Dual 2023 Eval\n(not yet in live backend)"]
    end
```

<details>
<summary><b>🔬 Click to expand: What are the 4 weather variables & bust thresholds? (Plain English)</b></summary>

Every day from **Day 1 to Day 10**, AETHER-BUST checks whether the **GFS forecast** is likely to disagree with **ERA5 reanalysis** by more than an operationally meaningful threshold:

| Variable | Everyday Meaning | Bust Threshold | Why It Matters |
|---|---|---:|---|
| **`t2m`** | Ground-level air temperature (2 m high) | **> 3.0 K (3°C)** | Heatwaves, cold snaps, agriculture & power-grid load planning |
| **`tp`** | Total daily rainfall (24-hour window) | **> 20.0 mm/24h** | Flash floods, urban drainage, monsoon surges, cyclone landfall |
| **`ws850`** | Low-level wind speed (~1.5 km altitude) | **> 5.0 m/s** | Monsoon jet surges, coastal squalls, cyclone intensity misses |
| **`z500`** | Mid-atmosphere pressure height (~5.5 km) | **> 60.0 gpm** | Large-scale steering waves (Western Disturbances, cyclone tracks) |

> **Important framing:** ERA5 is a historical **reanalysis** product (our best global gridded reconstruction), not a rain gauge in every village. So AETHER-BUST explicitly frames its target as **GFS-vs-ERA5 verification discrepancy** — never overclaiming it as exact point-station ground truth.

</details>

<details>
<summary><b>🧩 Click to expand: Why our model architecture makes sense (no hype)</b></summary>

We intentionally kept a physics-appropriate spatiotemporal neural architecture instead of swapping in a trendy giant model:
1. **U-Net Encoder/Decoder:** Sees *spatial* weather patterns across India (`128 × 128` grid at `0.25°`, from `6°N–37.75°N`, `68°E–99.75°E`) — coastlines, mountain ranges, cyclone eyes, monsoon troughs.
2. **ConvLSTM:** Remembers how errors *grow and move* across forecast Days 1 → 10.
3. **8-Head Causal Temporal Attention:** Lets Day 7 look back at Days 1–6 (never cheating by peeking into the future!).
4. **Two Output Heads:**
   - **Bust Probability** (`0–100%`, calibrated via Platt scaling on a separate calibration split)
   - **Expected Error Magnitude** (how big the mistake is in K, mm, gpm, or m/s)

</details>

---

## 📊 Historical Held-Out Evaluation — 2023 (BustNet V3.1-A — Active Verified Release)

Trained **from scratch on the full multi-year real NOAA GFSv16 + GEFS + ARCO-ERA5 corpus (`2021-04` to `2023-12`)** on an `NVIDIA RTX PRO 6000 Blackwell` (`Cloud Molab`, commit `6870a2d`, `torch 2.11.0+cu130`, `bfloat16`, **30 epochs in `758.1s`**, Best Macro Val PR-AUC **`0.4345`** at Ep 24 — **`+0.0616` over V3's `0.3729`**).

### Leakage-Free 4-Way Purged Splits (`remediation/v3_1_ablation_a/manifest.json`)
- **Train:** `478` cycles (`2021-04`–`2022H1`)
- **Validation (early stopping):** `74` cycles (`2022H2`)
- **Calibration (wide Platt + GEFS meta-blender + CSI thresholds):** `35` cycles
- **Held-Out Test (2023 ONLY — never used for gradients or calibration):** **`335` accepted historical `12Z` evaluation cycles spanning 2023** (plus the `64`-cycle focused extreme-weather subset covering windows around Cyclones **Mocha**, **Biparjoy**, **Michaung**, and **Peak Monsoon July 2023**)
- **Rejected honestly:** **`19`** cycles failed due to NOAA S3/GRIB errors or real precipitation-reset corruption — **zero silent zero-fills!**

### Held-Out 2023 Continuous Year-Round Benchmark (`335` cycles, Fixed Train-Ref BSS)
*(Why not "accuracy"? Because rare events like `z500` busts happen only `0.94%` of the time — a dumb model saying "no bust ever" gets 99.1% accuracy while catching zero disasters. We report **PR-AUC**, **AUROC**, **Brier Skill Score**, and **ECE** instead.)*

| Variable | Standalone Cal. PR-AUC | **Hybrid (BustNet + GEFS)** PR-AUC | GEFS Spread PR-AUC | Cal. AUROC | Cal. / Hyb. BSS (train-ref) | Per-Var ECE |
|---|---:|---:|---:|---:|---:|---:|
| **`t2m`** (> 3 K) | `0.5845` | **`0.5848`** | `0.3953` | `0.8436` | `+0.2676` / **`+0.2683`** | `0.0260` |
| **`tp`** (> 20 mm/24h) | **`0.5030`** | `0.5020` | `0.2292` | **`0.9159`** | **`+0.3023`** / `+0.3008` | **`0.0042`** |
| **`ws850`** (> 5 m/s) | **`0.3760`** | `0.3760` *(BustNet-only)* | *(no GEFS row)* | `0.8376` | **`+0.1614`** | `0.0232` |
| **`z500`** (> 60 gpm) | `0.0895` | **`0.2269`** | `0.2165` | `0.8521` | `-0.0318` / **`+0.0647`** | **`0.0028`** |

*64-cycle focused extreme-weather subset (direct vs V3): `t2m` `0.5305 → 0.5713` (Hyb `0.5717`) · `tp` `0.4989 → 0.5319` (Hyb `0.5350`) · `ws850` `0.3920 → 0.3967` · `z500` `0.0976 → 0.1514` (**Hyb `0.3262`**, beats GEFS `0.3052`!). Pooled ECE (diagnostic only): **`0.0103`** (`0` Platt bound hits).*

> **Honest Methodology — V3.1 Training Recipe Comparison (`A` vs `B`):** We also ran **Recipe B** (`930` ready cycles: `485/74/35/336`, `alpha_cap=0.992`, `z500_w=0.45`, archived in `remediation/v3_1_ablation_b/`), which flipped standalone continuous `z500` BSS positive (`+0.0197`, Hybrid `0.2409 / +0.0871`, 3× GEFS) — **but** a noisy `z500` spike on 74 val cycles froze Epoch 18 early, lowering `t2m`/`tp`/`ws850`. Note: because multiple parameters and accepted cycle counts differed (`478` vs `485` train) **and** final selection between A and B compared 2023 evaluation metrics, treat this as a **training-recipe comparison**, not a strictly isolated single-variable ablation or untouched test of candidate selection. We promoted **Recipe A** (`Best Fit`, Ep 24) because it wins **3 of 4 variables** (`t2m`, `tp`, `ws850`), **Macro PR-AUC (`0.4224` vs `0.4115` Hybrid)**, **all 4 2023 case-study windows**, and `t2m`/`tp`/`ws850` MAE/RMSE.

<details>
<summary><b>📈 Click to expand: Error Magnitude, Case Studies, Operational Alerts & ONNX Speed (V3.1 Ablation A)</b></summary>

#### 1. Error-Magnitude Regression Head (`Ye_hat` vs `|GFS − ERA5|`, 335 Continuous Cycles)
| Variable | MAE | RMSE | Bias (`pred − true`) |
|---|---:|---:|---:|
| `t2m` (K) | `1.4359` | `1.9194` | `+0.9113` |
| `tp` (mm/24h) | `4.2750` | **`8.4369`** | `+1.5262` |
| `z500` (gpm) | `8.6741` | `13.8092` | `-6.2360` |
| `ws850` (m/s) | `2.1222` | `2.7012` | `+1.5321` |

#### 2. 2023 Indian Extreme Weather Case Studies (Ablation A vs V3)
| Event | Cycles | Observed Bust Rate | **V3.1-A PR-AUC** | V3 PR-AUC | V3.1-A Brier |
|---|---:|---:|---:|---:|---:|
| **Cyclone Mocha (May 2023)** | 10 | `10.51%` | **`0.5674`** | `0.5208` | `0.0635` |
| **Monsoon Peak (Jul 2023)** | 21 | `11.16%` | **`0.5313`** | `0.5030` | `0.0720` |
| **Cyclone Biparjoy (Jun 2023)** | 12 | `11.35%` | **`0.5072`** | `0.4704` | `0.0737` |
| **Cyclone Michaung (Dec 2023)** | 9 | `8.26%` | **`0.5034`** | `0.4824` | `0.0530` |

#### 3. CPU Deployment Speed & ONNX Parity (`bustnet.onnx`, `53.79 MB`)
- **PyTorch CPU median:** `843.4 ms` per 10-day forecast
- **ONNX Runtime CPU median:** **`627.4 ms`** (`25.6%` faster on plain CPU!)
- **Exact parity max `|diff|`:** `bust = 2.26e-06`, `error = 1.47e-04`

#### 4. Operational Alert Metrics (Cal-Split Max-CSI Thresholds, 335 Continuous Cycles)
| Variable | Rec. Threshold | Precision | POD / Recall | CSI | High-Conf `@0.70` Prec / POD |
|---|---:|---:|---:|---:|---:|
| `t2m` | `0.30` | `53.53%` | `78.49%` | `0.4668` | **`76.37%`** / `11.73%` |
| `tp` | `0.20` | `49.84%` | `51.30%` | `0.3383` | **`87.69%`** / `14.65%` |
| `ws850` | `0.15` | `30.78%` | `51.43%` | `0.2384` | `63.89%` / `2.15%` |
| `z500` | `0.10` | `26.56%` | `16.23%` | `0.1120` | `22.16%` / `2.08%` |

</details>

---

## 🚀 Run It Locally

> **Binary weights notice (SIH26079):** Large `.pt` and `.onnx` files are excluded from Git via `.gitignore` and kept private during the active competition (provided to judges on request / during live evaluation). SHA-256 checksums are published in [artifact_manifest.json](remediation/model_release/artifact_manifest.json) and verified locally via `scripts/verify_model_artifacts.py`. Without weights, the stack intentionally starts in `BASELINE_MODE` (`Model Unavailable`).

**Prerequisites:** Docker Desktop (`>= 24`), ~8 GB RAM, free ports `5173`, `8000`, `27017`.

```powershell
# 1. Clone & configure
git clone https://github.com/anveshdulam/aether-bust-sih.git
cd aether-bust-sih
cp .env.example .env

# 2. Verify placed BustNet V3.1 Ablation A weights & hashes (backend/app/ml/weights/)
python scripts/verify_model_artifacts.py

# 3. Start localhost-bound Docker stack (MongoDB + FastAPI + React/Nginx)
docker compose up -d --build

# 4. Verify live health, model lifecycle, SHA-256 & calibration
curl.exe -sS http://127.0.0.1:8000/health
```

Open **http://127.0.0.1:5173**!

**What to try in the console:**
1. Check the **TopBar badge** → `GFS · Live` (or `GFS · Stale (>36h)` / `Demo (synthetic)` / `Model Unavailable`). Hover it to see exact UTC init time, SHA-256 prefix, model lifecycle, and Platt calibration status.
2. Click **`SYNC`** in the TopBar to pull the newest `12Z` 10-day NOAA GFS cycle directly from AWS S3 *(historical example: cycle `gfs_20261223_12z` synced in ~48 seconds on Dec 23, 2026; considered stale after 36h)*.
3. Select **Bust Probability**, drag the **Day 1–10 scrubber**, and switch between **Dark Radar** and **Daylight Chart** themes.
4. Click any flagged hotspot → inspect **XAI Attribution** (Grad-CAM heatmap + Integrated Gradients bar chart — gated strictly to verified trained checkpoints).
5. Open **Analyst** (top right) → ask *"Compare Day 1 vs Day 5 bust risk"* or *"What are the region stats over the Bay of Bengal?"* (computed directly from real BustNet arrays!).
6. Download **GeoJSON**, **GeoTIFF**, **NetCDF4**, or **Draft CAP-v1.2 XML** (clearly labeled as a human-review draft, never an official government warning).

<details>
<summary><b>⚙️ Click to expand: Production Docker Overlay, Local Dev & Keyboard Shortcuts</b></summary>

#### Authenticated Production Overlay
```powershell
# Hides MongoDB port from host, enforces mandatory auth & explicit container paths
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

#### Local Dev Without Docker (`backend/.venv` isolated w/ pinned `numpy 1.26.4` & `pandas<3`)
```powershell
cd backend
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

#### Key Environment Variables
| Variable | Default / Example | Purpose |
|---|---|---|
| `DOCKER_MONGO_URI` | `mongodb://mongo:27017` | Used inside Docker so host `.env`'s `127.0.0.1` never breaks container DNS |
| `MODEL_WEIGHTS_PATH` | Docker: `/app/app/ml/weights/bustnet_real_best.pt` | Explicit checkpoint path (empty = `BASELINE_MODE` / `Model Unavailable`) |
| `MODEL_EXPECTED_SHA256` | *(optional)* | Enforces exact SHA-256 verification before `weights_only=True` loading |
| `CALIBRATION_PATH` | Docker: `/app/app/ml/weights/calibration.json` | Stratified Platt scaling parameters + convergence diagnostics |
| `AUTO_SYNC_GFS` | `true` (`6.0h` interval) | Auto-polls NOAA AWS S3 for newest `12Z` 10-day GFS cycle |
| `RESTRICT_TO_TRAINED_CYCLE_HOUR` | `true` (`12Z`) | Prevents silent `00Z/06Z/18Z` domain shift |
| `GEMINI_API_KEY` | *(optional)* | Enables the docked AETHER Analyst chatbot |

#### Keyboard Shortcuts
`←` / `→` Step lead day backward/forward · `C` Toggle baseline compare overlay · `Esc` Close selected point / XAI panel

</details>

---

## ✅ Honest Capability Matrix

| Capability | Status | Evidence / Notes |
|---|---|---|
| **BustNet architecture** (U-Net + ConvLSTM + 8-head causal attention) | Implemented | `backend/app/ml/architecture.py` (`13,279,048` params) |
| **Strict GFS / GEFS / ERA5 validation layer** | Implemented | `backend/app/data/` (binary `eccodes` `stepRange`, explicit units, no zero-fill, `tp_6h_spread`) |
| **4-way purged splits & atomic versioned cache** | Implemented | `backend/app/data/dataset_integrity.py` (`train/val/calibration/test`, `>=10d` purge) |
| **Canonical feature & target schemas** | Implemented | `feature_schema.json` (`c10_v1`), `target_schema.json` (`v4_gfs_era5_v1`) |
| **BustNet V3.1 Ablation A (full corpus, promoted)** | **Implemented & Verified** | `remediation/v3_1_ablation_a/` (`922` ready cycles, `0` Platt bound hits, `7/7` SHA-256 verified) |
| **BustNet V3.1 Ablation B (`z500` focal/weight study)** | Archived Ablation | `remediation/v3_1_ablation_b/` (`930` cycles, flipped standalone `z500` BSS positive) |
| **ONNX Runtime CPU acceleration** | **Implemented & Verified** | `627.4 ms` median, `bust max |diff| = 2.26e-06`, `error = 1.47e-04` |
| **Live Docker Compose stack (`127.0.0.1`)** | **Implemented & Verified** | `aether_mongo` + `aether_backend` (`healthy`, `TRAINED_READY`, `b4ab8919...`) + `aether_frontend` (`HTTP 200`) |
| **Explainability (Grad-CAM + Integrated Gradients)** | Implemented | Verified-checkpoint gate (HTTP `503` otherwise), CPU/CUDA device-safe, `API_IG_STEPS=8` |
| **Chatbot & AI Analyst** | Implemented | Single `chat_tools.py` registry, real-array `compare_days`, full `region_stats`, `0.15` XAI gate, runtime provenance |
| **Automated tests & GitHub Actions CI** | **Implemented & Green** | `.github/workflows/ci.yml` (`node24` actions, `39/39` CI+V3.1 pytest, Vitest `3/3`, Vite build, **`docker-smoke`** green) |
| **Live NOAA S3 GFS auto-sync (`12Z`)** | **Implemented & Verified** | Verified historical sync `gfs_20261223_12z` on Dec 23, 2026 (`no_bust_score` avg `92.05%`; complement of weighted risk, not epistemic uncertainty) |
| **Frozen V2 baseline archive** | Archived | `remediation/v2_baseline/` & `.tools/v2_frozen_baseline/` |
| **Binary `.pt`/`.onnx` distribution** | Private During SIH26079 | Excluded via `.gitignore`; hashes published in `SHA256SUMS` (verify with `scripts/verify_model_artifacts.py`) |
| **Live GEFS hybrid runtime blending & `z500` specialist** | Planned | Offline GEFS meta-blender verified in V3.1 eval; runtime backend runs standalone BustNet |
| **ECMWF operational integration / global grid** | Planned | Currently NOAA GFS `12Z`, India `0.25°` (`128×128`) |
| **Official NDMA / IMD warning dispatch** | Not Demonstrated | Exports draft OASIS CAP-v1.2 XML for human forecaster review only |

---

## 🛠️ Remediation History (Phases 0–14 + V3.1)

*(The earlier synthetic prototype log is archived at [docs/history/legacy_prototype_phase_log.md](docs/history/legacy_prototype_phase_log.md).)*

<details>
<summary><b>Click to expand: Every scientific, ML & security fix from Phases 0–14 + Live Docker</b></summary>

- **Phase 0 (`84d81d5`):** Froze V2 baseline byte-for-byte with SHA-256 checksums, env snapshot, and honest path audit.
- **Phase 1 (`8a1a5be`):** Added shared GFS/GEFS/ERA5 validators (`eccodes` binary `stepRange` check because `cfgrib` strips `GRIB_stepRange`), explicit unit conversion, no silent zero-fill on `tp`/`cape`, `tp_6h_spread` mask, and strict 24h ERA5 windows.
- **Phase 2 (`92e398d`):** Enforced 4-way purged splits (`train/val/calibration/test`), strictly train-only base rates & focal weights (eliminated test-set leakage), fatal errors on empty splits, atomic SHA-256 cycle caches, and `12Z` cycle policy.
- **Phase 3 (`137dc7c`):** Created canonical `feature_schema.json` (`z500_anom` explicitly documented as fixed offset `z500_offset_5820`) & `target_schema.json` (ERA5 reanalysis framing).
- **Phase 4 (`a62e2c4`):** Built `backend/app/ml/evaluation.py` (fixed train-ref BSS, per-variable/lead reliability + ECE, cycle/event block bootstrap CIs, regression MAE/RMSE/Bias, operational POD/FAR/CSI, reproducible stratified Platt w/ bound-hit & wide-bound sensitivity).
- **Phases 5–6 (`35ccbca`, `7a6f195`, `607dae9`):** Added full `train_history.json` & `manifest.json` exports + SHA-256 metadata in Marimo notebook (`scripts/marimo_real_training.py`) and fixed missing `fsspec`/`zarr` cell params.
- **Phase 7 (`46c228b`):** Enforced `torch.load(..., weights_only=True)` + `strict=True` + optional `MODEL_EXPECTED_SHA256`, added release manifest, model card & `verify_model_artifacts.py`.
- **Phase 8 (`d93cbc8`):** Added explicit `ModelLifecycle` enum, removed fallback `no_bust=1.0 → Critical` fusion bug, canonicalized `BaselineDetector`, built manifest-driven run registry (`run_manifest.json`), hash-keyed prediction cache, and `/health` provenance.
- **Phase 9 (`d03f1fb`):** Gated XAI strictly to verified checkpoints (HTTP `503` otherwise), aligned CPU/CUDA device tensors, raised `API_IG_STEPS` `2 → 8`, and reworded narratives as non-causal model sensitivity.
- **Phase 10 (`4dba11e`):** Fixed chatbot `_compare_days()` to diff actual BustNet arrays, expanded `_get_region_stats()`, added `0.15` XAI min-risk gate, and wired runtime `status_dict()` provenance.
- **Phase 11 (`1b40894`):** Added live/stale (`>36h`) GFS badges, `Model Unavailable` badge, rich provenance tooltip, and draft CAP human-review disclaimer.
- **Phase 12 (`146e7eb`, `bae7964`):** Hardened Compose to `127.0.0.1` bindings, explicit `/app/app/ml/weights/` paths, added authenticated `docker-compose.prod.yml`, and fixed host `.env` `MONGO_URI` DNS override (`DOCKER_MONGO_URI:-mongodb://mongo:27017`).
- **Phase 13 (`ff7d39f`, `c6b8698`):** Added GitHub Actions CI, isolated `backend/.venv`, pinned `pandas>=2.0,<3`, added `scikit-learn>=1.4.0`, and updated stale test provenance check.
- **Phase 14 + V3 (`42ad222`, `31e8096`):** Trained, calibrated, evaluated, ONNX-exported, and verified **BustNet V3** (`361` real cycles), untracked 5 legacy synthetic scripts from Git (kept locally on PC), and published this interactive guide.

</details>

---

## 🎯 Tough Questions Judges Ask

<details>
<summary><b>Q1: "Are you predicting exact ground-truth weather failures?"</b></summary>

No — our target is the **GFS-vs-ERA5 verification discrepancy** at `0.25°` resolution. ERA5 is the best global reanalysis reference, not a physical rain gauge in every village. Independent station/radar validation is on our roadmap.
</details>

<details>
<summary><b>Q2: "Why does BustNet lose to GEFS spread on <code>z500</code>?"</b></summary>

On rare 500 hPa height busts (`1.46%` base rate), BustNet V3 gets `PR-AUC 0.0976` (`AUROC 0.8309`, `BSS +0.0185`) vs GEFS spread logistic at **`0.3028`** (`AUROC 0.9683`, `BSS +0.1255`), and emits `0` alerts at `p >= 0.50`. Smooth planetary-wave divergence is well captured by ensemble spread; BustNet's strongest advantage is in surface & convective fields (`t2m`, `tp`, `ws850`). We intentionally report this gap openly instead of hiding it.
</details>

<details>
<summary><b>Q3: "Your test set has 41 million grid predictions — are those 41 million independent events?"</b></summary>

No! They come from **`64` correlated 2023 forecast cycles** (`4` variables × `10` leads × `128 × 128`). Adjacent cells and lead days are correlated, so our Phase 4 protocol uses **cycle- and event-cluster block bootstrap** 95% confidence intervals rather than pretending every pixel is independent.
</details>

<details>
<summary><b>Q4: "Do your XAI plots prove what physically caused the forecast failure?"</b></summary>

No. Integrated Gradients and Grad-CAM show which input channels most strongly influenced **the model's predicted risk** relative to the normalization-mean (`norm_stats.json` `MU`) baseline — model sensitivity, not physical atmospheric causality.
</details>

<details>
<summary><b>Q5: "What happens if your model file is missing or corrupted?"</b></summary>

The backend **refuses to fake AI output**. It sets `model_lifecycle = BASELINE_MODE` or `LOAD_FAILED`, sets `model_loaded = false`, disables XAI (`HTTP 503`), shows a red **`Model Unavailable`** badge in the UI, and tells the chatbot honestly that no verified checkpoint is loaded.
</details>

---

## ⚠️ Known Limitations (Honest Scope)
- **Standalone `z500` vs Hybrid:** Standalone BustNet V3.1-A `z500` (`PR-AUC 0.0895`, `BSS -0.0318` continuous) trails GEFS Spread Logistic (`0.2165`, `+0.0268`). The **offline GEFS + lead-day meta-blender** beats GEFS (`0.2269 / +0.0647` continuous; `0.3262` on 64-event), while Ablation B reached `0.2409 / +0.0871` (`3×` GEFS). Runtime backend blending is planned next.
- **Regression Metrics:** Reports `MAE`, `RMSE`, and `Bias`; Pearson/Spearman correlation and bust-only breakdowns are planned. `ws850` MAE (`2.12 m/s`) is `42%` of its `5 m/s` threshold.
- **`z500_anom` Semantics & Cycle Hour:** `z500_anom` is currently a fixed offset (`z500 − 5820.0`, semantic name `z500_offset_5820`), not a seasonal day-of-year anomaly. Training uses `12Z` cycles only (`RESTRICT_TO_TRAINED_CYCLE_HOUR=true`).
- **Time & Spatial Resolution:** Ten daily lead steps over India `0.25°` (`128 × 128`) grid; sub-daily convective bursts and Survey of India district polygon boundaries are future upgrades.
- **Note on Repo Cleanup:** Legacy synthetic training/smoke scripts were removed from Git tracking (kept safely on disk if needed locally); only `backend/data/generator.py` remains tracked because `inference.py` and `pytest` fixtures import it directly.

---

## 👥 Team (TechBytes · ID 128249 · VIT Bhopal University)
- **Dulam Anvesh Goud** · Team Leader / Backend & ML
- **Mummadi Nageshwar Reddy** · ML Engineer
- **Yatham Jathindra Reddy** · Frontend Developer
- **Nomaan Ahmed** · Data Engineer
- **Kirti** · UI/UX Designer
- **Kashish Hasani** · DevOps & Testing

## 📜 Data Sources & License
- **NOAA GFS & GEFS** (AWS Open Data S3) · **ERA5** (Copernicus Climate Change Service / Google Cloud ARCO-ERA5)
- Built with PyTorch, ONNX Runtime, Captum, FastAPI, MongoDB, React 18, Deck.gl, and Google Gemini.
- Contains modified Copernicus Climate Change Service information [2026].
- **License:** MIT License
