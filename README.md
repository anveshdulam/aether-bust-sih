# 🌩️ AETHER-BUST
**An AI console that predicts when and where weather forecast models will fail, and explains why.**

[📄 SIH presentation](AETHER-BUST_SIH2026_SMART_AUTOMATION.pdf) | [📖 Complete Architecture & Context Guide](PROJECT_CONTEXT.md)

## SIH 2026 Details
| | |
|---|---|
| Problem Statement ID | SIH26079 |
| Problem Statement Title | AI-Based Forecast Bust Detection for Medium-Range Weather Forecasts |
| Organization / Ministry | Ministry of Earth Sciences (MoES) |
| Theme / Category | Smart Automation / Software |
| Team Name / ID | TechBytes / 128249 |
| Institution | VIT Bhopal University, Sehore |

## ⚡ For Judges: 2-Minute Overview
- **Problem:** Medium-range weather forecasts (GFS/ECMWF) occasionally fail spectacularly ("busts"). These unpredicted failures catch disaster agencies off guard, leading to poor emergency response.
- **Solution:** AETHER-BUST is an AI layer that runs alongside traditional NWP models. It predicts the probability of a forecast bust, the expected error magnitude, and uses XAI to explain which atmospheric variables are driving the failure.
- **Run it:** `git clone https://github.com/anveshdulam/aether-bust-sih.git && cd aether-bust-sih && cp .env.example .env && docker compose up --build` → http://localhost:5173
- **Where to look:** Open the map → Select the **Bust Probability** layer → Click any flagged point → View the XAI attribution panel → Click **Analyst** in the top bar for a deeper briefing → Click **SYNC** to pull the latest live NOAA GFS cycle.

## ✅ Capability Status (Implemented vs Reported vs Planned)
| Capability | Status | Evidence / Notes |
|---|---|---|
| **BustNet architecture** (U-Net + ConvLSTM + 8-head causal TemporalSelfAttention) | Implemented | `backend/app/ml/architecture.py` (`[B, 10, 10, 128, 128] -> [B, 10, 4, 128, 128]`) |
| **Validated GFS / GEFS / ERA5 data engineering layer** | Implemented | `backend/app/data/` (binary `eccodes` `stepRange` checks, explicit unit conversion, no zero-fill on `tp`/`cape`, `tp_6h_spread` mask, strict 24h ERA5 window) |
| **4-way purged splits & versioned atomic cycle cache** | Implemented | `backend/app/data/dataset_integrity.py` (`train/val/calibration/test`, `>= 10d` purge, train-only stats & focal alpha, `cycle_manifest.json`) |
| **Canonical feature & target schemas** | Implemented | `backend/app/ml/feature_schema.json` (`c10_v1`, `z500_anom` = `z500_offset_5820`), `target_schema.json` (`v4_gfs_era5_v1`, GFS-vs-ERA5 framing) |
| **Phase 4 evaluation & stratified Platt protocol** | Implemented | `backend/app/ml/evaluation.py`, `scripts/evaluate_model.py` (fixed train-ref BSS, per-var/lead reliability + ECE, block bootstrap CIs, regression & op metrics) |
| **Safe checkpoint loading & release verification** | Implemented | `weights_only=True`, `strict=True`, `MODEL_EXPECTED_SHA256`, `scripts/verify_model_artifacts.py` (`5/5` V2 files verified locally; `.pt`/`.onnx` gitignored) |
| **BustNet V3 real-data checkpoint, history & manifest** | Implemented & Verified | Trained on Cloud Molab RTX PRO 6000 (`607dae9`, `361` ready cycles: `229/36/32/64`, `5` rejected S3/GRIB failures); full `train_history.json` & `manifest.json` tracked in `remediation/v3_release/`; frozen V2 archived in `remediation/v2_baseline/` |
| **Live NOAA S3 GFS auto-sync (`12Z` policy)** | Implemented | `backend/app/services/gfs_ingest_service.py` writes verifiable `run_manifest.json`; `RESTRICT_TO_TRAINED_CYCLE_HOUR=true` |
| **Inference lifecycle, run registry & cache hashing** | Implemented | `ModelLifecycle` enum, manifest-driven `default_run_id()`, `p_bust` vs `no_bust_score`, hash-keyed `inference_meta.json`, `/health` provenance |
| **Explainability (Grad-CAM & Integrated Gradients)** | Implemented | Strictly gated to verified checkpoints (HTTP `503` otherwise), device-matched CPU/CUDA tensors, `API_IG_STEPS=8`, non-causal wording |
| **Operational Dashboard, Chatbot & Draft CAP Export** | Implemented | Dual-theme React/Deck.gl UI, live/stale GFS (`>36h`) & `Model Unavailable` badges, real-array `compare_days`, full `region_stats`, draft CAP XML w/ human-review disclaimer |
| **Synthetic demo training script** | Demo / Smoke-Test Only | `scripts/train_bustnet.py` (prints explicit warning; do NOT report as real NWP model) |
| **GitHub Actions CI & hardened Compose overlays** | Implemented | `.github/workflows/ci.yml`, `docker-compose.yml` (localhost-bound, explicit `/app/app/ml/weights/`), `docker-compose.prod.yml` (Mongo auth + private net) |
| **ECMWF operational integration** | Planned | Not yet implemented |
| **Global domain coverage** | Planned | Currently India `0.25°` (`128x128`) domain |
| **Official government / NDMA alert delivery** | Not Demonstrated | Exports draft OASIS CAP-v1.2 XML for human forecaster review only |

## Problem & Why Existing Approaches Fall Short
**What is a "Bust"?** A forecast bust occurs when a deterministic numerical weather model (like GFS) deviates from observational analysis (like ERA5) by an extreme margin exceeding operational failure thresholds $\tau_v$ ($3.0^\circ\text{C}$ for $t2m$, $20\text{ mm/24h}$ for $tp$, $60\text{ gpm}$ for $z500$, $5.0\text{ m/s}$ for $ws850$). In future iterations, these fixed thresholds will be augmented with localized seasonal 90th-percentiles.

Ensemble forecast spread indicates general uncertainty, but fails to definitively predict *where* and *why* a specific deterministic forecast will bust. While new AI weather models (like Pangu-Weather) predict the weather itself, they don't predict the *failures* of operational numerical models.

## Solution Overview
AETHER-BUST frames the problem as an image-to-image translation task. 

1. **Input:** GFS forecasts and atmospheric variables are passed into a Deep Learning architecture.
2. **Model (BustNet):** A hybrid U-Net + ConvLSTM network processes spatial and temporal relationships.
3. **Output:** The model outputs a Bust Probability Map (0-100%) and an Error Magnitude Map.
4. **XAI:** Integrated Gradients mathematically attributes the bust prediction back to the original input variables, providing meteorologists with trust and explainability.

## Key Features
| Feature | Description |
|---|---|
| **Bust Probability & FRI Overlay** | 10-day lead time spatial mapping of calibrated bust risk & 4-tier Forecast Reliability Index (explicitly distinct from IMD hazard warnings). |
| **Error Magnitude Estimation** | Predicts the severity of the bust (e.g., geopotential height error). |
| **District & Alert Exports** | 32 high-risk Indian district hubs, GeoJSON/NetCDF4/GeoTIFF downloads, and OASIS CAP-v1.2 XML alerts. |
| **XAI Attribution** | Integrated Gradients pinpoints the driving variables (e.g., humidity, wind). |
| **AETHER Analyst** | Docked Gemini meteorological analyst that inspects map state, runs tools, and explains synoptic bust drivers. |
| **Dual Operational Themes** | Switchable **Dark Radar** and **Daylight Chart** meteorological workstation themes + 1-click TopBar **SYNC** for live NOAA GFS cycles. |

## Keyboard Shortcuts
| Key | Action |
|---|---|
| `Left Arrow` | Step backward in time (decrease lead time) |
| `Right Arrow` | Step forward in time (increase lead time) |
| `C` | Toggle Compare Mode (Baseline Error Overlay) |
| `Escape` | Deselect region and close XAI attribution panel |

## Screenshots & Operational Console
![AETHER-BUST Operational Console](docs/screenshots/aether_bust_console.png)
*Figure 1: Live AETHER-BUST Operational Workstation (Dark Radar theme) showing the auto-synced `14 Dec 2026, 00Z · GFS` run, Deck.gl geospatial confidence overlay over the India 0.25° domain, 4-tier Domain FRI bar, 10-day lead-time scrubber, telemetry horizon, and XAI panel.*

## Tech Stack
- **Frontend:** React 18, Node 18+, TypeScript, Vite, Tailwind CSS, Zustand, Deck.gl, Leaflet
- **Backend:** Python 3.11, FastAPI, PyTorch, Captum (XAI), Motor (Async MongoDB), xarray
- **Database:** MongoDB
- **AI Integration:** Google Gemini API (AETHER Chatbot)
- **Deployment:** Docker, Docker Compose

## Getting Started
**Prerequisites:** Docker ≥ 24.0, 8+ GB RAM, ports 5173/8000/27017 free. Python 3.11+ and Node.js 18+ for local dev.

1. Clone the repository: `git clone https://github.com/anveshdulam/aether-bust-sih.git`
2. Configure environment: `cp .env.example .env` (Set `GEMINI_API_KEY` for the chatbot. The app will run without it, but the chatbot will be disabled).
3. Start the stack: `docker compose up -d --build`
4. Open the dashboard at `http://localhost:5173`

**Run without Docker (Local Dev):**
- **Backend:** `cd backend && pip install -r requirements.txt && python -m uvicorn app.main:app --reload`
- **Frontend:** `cd frontend && npm install && npm run dev`

**Troubleshooting:**
- *MongoDB Connection Error:* Ensure MongoDB is running locally on port 27017 if running without Docker.
- *Solid Color Map Issue:* Clear `backend/artifacts` to remove stale predictions when switching model weights.

## Environment Variables
| Variable | Purpose | Required |
|---|---|---|
| `MONGO_URI` | MongoDB connection string | Yes |
| `MODEL_WEIGHTS_PATH` | Path to PyTorch `.pt` weights | Optional (Default: empty = `BASELINE_MODE` / `Model Unavailable`. Locally use `backend/app/ml/weights/bustnet_real_best.pt`; in Docker use `/app/app/ml/weights/bustnet_real_best.pt`.) |
| `MODEL_EXPECTED_SHA256` | Expected checkpoint SHA-256 | Optional (when set, verifies digest before `weights_only=True` loading; see `remediation/model_release/SHA256SUMS`) |
| `CALIBRATION_PATH` | Path to `calibration.json` | Optional (auto-loads sibling `calibration.json`; in Docker use `/app/app/ml/weights/calibration.json`) |
| `AUTO_SYNC_GFS` | Auto-poll NOAA S3 for latest GFS cycle | Optional (`True` by default; `AUTO_SYNC_INTERVAL_HOURS` defaults to `6.0`) |
| `TRAINED_CYCLE_HOUR` / `RESTRICT_TO_TRAINED_CYCLE_HOUR` | Enforce trained `12Z` cycle policy | Defaults: `12` / `true` |
| `GEMINI_API_KEY` | API key for the AETHER Chatbot | No (Chatbot disabled without it) |
| `CDSAPI_KEY` | Copernicus API Key for historical data | No (For training only) |

## API Reference
| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/forecast-runs` | `GET` | List available model runs |
| `/api/v1/forecast-runs/sync-latest` | `POST` | Stream newest complete 10-day NOAA S3 GFS cycle and run BustNet V2 inference |
| `/api/v1/bust/tiles/{z}/{x}/{y}` | `GET` | Fetch vector/raster tiles for probability/error maps |
| `/api/v1/reliability-summary` | `GET` | 4-tier Forecast Reliability Index breakdown & calibrated grid stats |
| `/api/v1/district-summary` | `GET` | Top risk aggregation across 32 Indian district hubs |
| `/api/v1/telemetry/run-metrics` | `GET` | 10-day confidence curve & held-out 2023 benchmark telemetry |
| `/api/v1/attribution` | `GET` | Get XAI Integrated Gradients attribution for a coordinate |
| `/api/v1/export` | `GET` | Download layers as GeoJSON, GeoTIFF, NetCDF4, or OASIS `CAP-v1.2 XML` (`format=cap`) |
| `/api/v1/chat` | `POST` | Stream responses from the AETHER AI Chatbot |

## Evaluation Results (Held-Out 2023 Real GFSv16 + GEFS + ERA5, 64 Cycles — BustNet V3 Active Release)
| Variable | BustNet V3 (Cal.) PR-AUC | GEFS Spread PR-AUC | BustNet V3 AUROC | BustNet V3 Brier | BustNet V3 BSS (train-ref) | GEFS Spread BSS | Per-Var ECE |
|---|---|---|---|---|---|---|---|
| `t2m` (Temp > 3 K, rate 0.2283) | **0.5305** | 0.3996 | **0.8279** | **0.1361** | **+0.2275** | +0.0390 | 0.0409 |
| `tp` (Precip > 20 mm/24h, rate 0.0564) | **0.4989** | 0.2775 | **0.8966** | **0.0389** | **+0.2687** | +0.0713 | 0.0166 |
| `ws850` (Wind > 5 m/s, rate 0.1115) | **0.3920** | 0.1115 | **0.7942** | **0.0869** | **+0.1247** | n/a | 0.0373 |
| `z500` (500hPa > 60 gpm, rate 0.0146) | 0.0976 | **0.3028** | 0.8309 | 0.0142 | +0.0185 | **+0.1255** | 0.0057 |

*V3 Regression MAE / RMSE / Bias:* `t2m` `1.36 K / 1.86 K / +0.68`, `tp` `4.40 mm / 10.87 mm / -1.82`, `z500` `10.10 gpm / 16.33 gpm / -9.51`, `ws850` `1.77 m/s / 2.43 m/s / +0.37`.
*2023 Indian Case Studies (Calibrated BustNet V3):* Cyclone Mocha (`PR-AUC 0.5208`, `Brier 0.0668`), Monsoon Peak Jul 2023 (`0.5030`, `0.0749`), Cyclone Michaung (`0.4824`, `0.0535`), Cyclone Biparjoy (`0.4704`, `0.0769`).
*ONNX Runtime CPU (`bustnet.onnx`, `53.79 MB`):* `633.8 ms` median vs PyTorch `877.3 ms` (`bust` max `|diff| = 1.25e-06`, `error` max `|diff| = 3.53e-05`).
*Full V3 evidence:* `remediation/v3_release/{train_history.json,manifest.json}` and `remediation/model_release/model_card.md`. (Frozen V2 archived in `remediation/v2_baseline/`.)

## SIH Evaluation Criteria
- **Innovation:** Predicting the *failure* of models rather than predicting the weather itself. Applying XAI (Integrated Gradients) to meteorology.
- **Feasibility:** Utilizes public operational data (GFS/ERA5) and runs on standard commodity hardware.
- **Scalability:** Built on a tiled vector approach (Deck.gl/FastAPI) allowing scaling from regional 128×128 grids to global high-resolution domains.
- **Impact:** Empowers disaster management agencies to prepare alternative plans when operational forecasts are flagged as unreliable.
- **Responsible AI:** Acts as a "human-in-the-loop" warning system. It is not a replacement for official forecasts, but a tool to quantify their reliability.

## Limitations
- **Target Framing:** Models predict **GFS-vs-ERA5 verification discrepancies** (reanalysis reference, not exact point-station ground truth).
- **Platt Upper-Bound Hits:** On the dedicated 32-cycle V3 calibration split, `t2m` (`wide=2.5273`), `tp` (`wide=2.5773`), and `ws850` (`wide=2.9925`) hit `a=2.5` (all converged `PGTOL`); `z500` (`a=2.1777`) stayed interior.
- **Z500 Weakness:** On rare 500 hPa height busts (`1.46%` base rate), BustNet V3 (`PR-AUC 0.0976`, `AUROC 0.8309`, `BSS +0.0185`) still underperforms GEFS spread (`PR-AUC 0.3028`, `AUROC 0.9683`, `BSS +0.1255`) and emits 0 alerts at `p >= 0.50`.
- **Channel Semantics & Cycle Policy:** `z500_anom` is currently a fixed offset (`z500 - 5820.0`, semantic name `z500_offset_5820`), not a seasonal climatological anomaly. Live sync is restricted to `12Z` cycles to match training.
- **Resolution & Coverage:** Ten daily lead steps over India `0.25°` (`128x128`) grid; 32 regional hub aggregations rather than official Survey of India district polygons.
- **Explainability:** Integrated Gradients and Grad-CAM report **model input sensitivity**, not physical meteorological causality.

## Roadmap
- Integrate ECMWF operational forecasts alongside GFS.
- Expand spatial domain to full global coverage.
- Add temporal feature tracking for cyclone trajectory bust analysis.

## Team
- **Dulam Anvesh Goud** · Team Leader / Backend & ML
- **Mummadi Nageshwar Reddy** · ML Engineer
- **Yatham Jathindra Reddy** · Frontend Developer
- **Nomaan Ahmed** · Data Engineer
- **Kirti** · UI/UX Designer
- **Kashish Hasani** · DevOps & Testing

## Data Sources & Acknowledgements
- ERA5 (Copernicus Climate Change Service / ECMWF)
- NOAA GFS
- Built using PyTorch, FastAPI, and React.
- Contains modified Copernicus Climate Change Service information [2026].

## License
MIT License
