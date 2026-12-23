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

## ✅ What's Real vs Simulated
| Component | Status | Details |
|---|---|---|
| **BustNet architecture** (U-Net + ConvLSTM + Temporal Attention) | Implemented | Strict tensor contract $[B, 10, 10, 128, 128] \to [B, 10, 4, 128, 128]$ |
| **Data pipeline** (Live NOAA S3 GFS & ERA5) | Implemented | `backend/app/services/gfs_ingest_service.py` (startup + 6h auto-sync & `POST /forecast-runs/sync-latest`) and `scripts/ingest_real_runs.py` stream 10-day NOAA AWS S3 GFS `.idx` cycles into `backend/artifacts/` + MongoDB |
| **Training split** (Leakage-free temporal split) | Completed (350 real cycles) | Full-season extreme corpus: Train (`2021-04`–`2022-07` incl. Jan–Feb 2022 Winter WD, `230` cycles), Val (`2022-08`–`2022-12`, `56` cycles), Held-Out Test (`2023-01`–`2023-12`, `64` cycles) via NOAA GFSv16/GEFS S3 + Google Cloud ARCO-ERA5 |
| **Model weights & Calibration** | Available (V2) | Trained on Cloud Marimo RTX PRO 6000 (`bustnet_real_best.pt`, per-var focal balance + macro PR-AUC ckpt) with constrained Platt Calibration (`calibration.json`) and live ONNX Runtime CPU serving (`bustnet.onnx`, `53.79 MB`) |
| **Live Real GFS + Demo Fallback** | Implemented | Automatic NOAA S3 GFS 10-day sync (`2026-12-14 00Z`, `2026-12-09 12Z`, Cyclone Biparjoy, Cyclone Mocha) served alongside deterministic synthetic demo runs |
| **Integrated Gradients attribution** | Implemented | Captum-based driver attribution with convergence delta tracking |
| **Operational Dashboard, API, Chatbot** | Implemented | FastAPI backend, Dark Radar / Daylight Chart React/Deck.gl workstation UI, FRI 4-tier index, Indian district hubs (`32`), OASIS CAP-v1.2 XML export, docked Gemini SSE Analyst |
| **Held-out validation on real 2023 busts** | Completed (`64` test cycles) | Outperforms Climatology, Persistence & GEFS Spread on `t2m` (PR-AUC `0.5320`, BSS `+0.2274`), `tp` (PR-AUC `0.5014`, BSS `+0.2890`), and `ws850` (PR-AUC `0.3697`, BSS `+0.1310`), plus `z500` AUROC `0.8211` |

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
| `MODEL_WEIGHTS_PATH` | Path to PyTorch `.pt` weights | Optional (Default: empty string. If blank or file not found, falls back to statistical baseline; for ML inference set e.g. `backend/app/ml/weights/bustnet_real_best.pt`, auto-loads sibling `bustnet.onnx` and `calibration.json`) |
| `AUTO_SYNC_GFS` | Auto-poll NOAA S3 for latest GFS cycle | Optional (`True` by default; `AUTO_SYNC_INTERVAL_HOURS` defaults to `6.0`) |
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

## Evaluation Results (Held-Out 2023 Real GFSv16 + GEFS + ERA5, 64 Cycles — BustNet V2)
| Variable | BustNet (Cal.) PR-AUC | GEFS Spread PR-AUC | BustNet (Cal.) AUROC | BustNet (Cal.) Brier | BustNet (Cal.) BSS | GEFS Spread BSS |
|---|---|---|---|---|---|---|
| `t2m` (Temp > 3°C, rate 0.2283) | **0.5320** | 0.3996 | **0.8259** | **0.1361** | **+0.2274** | +0.0886 |
| `tp` (Precip > 20mm, rate 0.0564) | **0.5014** | 0.2775 | **0.8962** | **0.0378** | **+0.2890** | +0.0937 |
| `ws850` (Wind > 5 m/s, rate 0.1115) | **0.3697** | 0.1115 | **0.7944** | **0.0861** | **+0.1310** | -0.0082 |
| `z500` (500hPa > 60 gpm, rate 0.0146) | 0.1427 | **0.3028** | 0.8211 | 0.0144 | +0.0033 | **+0.1124** |

*2023 Indian Case Studies (Calibrated BustNet V2):* Cyclone Mocha (`PR-AUC 0.5415`, `Brier 0.0649`), Monsoon Peak Jul 2023 (`0.4855`, `0.0750`), Cyclone Michaung (`0.4850`, `0.0536`), Cyclone Biparjoy (`0.4741`, `0.0758`).
*ONNX Runtime CPU (`bustnet.onnx`, `53.79 MB`):* `657.7 ms` median vs PyTorch `841.3 ms` (`bust` max `|diff| = 1.25e-06`, `error` max `|diff| = 4.86e-05`).

## SIH Evaluation Criteria
- **Innovation:** Predicting the *failure* of models rather than predicting the weather itself. Applying XAI (Integrated Gradients) to meteorology.
- **Feasibility:** Utilizes public operational data (GFS/ERA5) and runs on standard commodity hardware.
- **Scalability:** Built on a tiled vector approach (Deck.gl/FastAPI) allowing scaling from regional 128×128 grids to global high-resolution domains.
- **Impact:** Empowers disaster management agencies to prepare alternative plans when operational forecasts are flagged as unreliable.
- **Responsible AI:** Acts as a "human-in-the-loop" warning system. It is not a replacement for official forecasts, but a tool to quantify their reliability.

## Limitations
- Although V2 boosted `z500` (`1.46%` base rate) from `0.0221` to `0.1427` PR-AUC (`0.8211` AUROC) by training on winter Western Disturbances with inverse-frequency class weighting, smooth 500 hPa planetary wave divergence is still captured best by GEFS ensemble spread (`0.3028` PR-AUC, `0.9683` AUROC); `BustNet`'s strongest skill advantage is in convective/boundary-layer fields (`t2m`, `tp`, `ws850`).
- Current multi-year training (`2021–2023`) uses NOAA AWS GFSv16 + ARCO-ERA5 (since AWS `noaa-gfs-bdp-pds` begins `2021-01-01`). Dynamic seasonal 90th-percentile thresholds and full Survey of India district polygon shapefiles are on the post-SIH roadmap (current district hub metrics aggregate 32 official coastal/monsoon/Himalayan hub areas).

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
