# AETHER-BUST: Project Master Architecture & Context Guide

> **Target Audience**: AI Agents, Code Reviewers, Systems Architects, and Domain Meteorologists.  
> **Purpose**: Single comprehensive reference containing the complete technical specification, domain mathematics, codebase architecture, operational workflows, and future improvement vectors for AETHER-BUST.

---

## 1. Executive Summary & Problem Context

### 1.1 The Challenge (Smart India Hackathon 2026)
* **Problem Statement ID**: `SIH26079`
* **Title**: AI-Based Forecast Bust Detection for Medium-Range Weather Forecasts
* **Ministry / Organization**: Ministry of Earth Sciences (MoES), Government of India
* **Theme**: Smart Automation / Disaster Management / Computational Meteorology
* **Team**: TechBytes (Team ID: 128249), VIT Bhopal University

### 1.2 The Meteorological Problem: What is a "Forecast Bust"?
Modern medium-range weather forecasting relies on Numerical Weather Prediction (NWP) systems—such as NOAA's **Global Forecast System (GFS)**, ECMWF's **Integrated Forecasting System (IFS)**, and IMD's **NCUM (National Centre for Medium Range Weather Forecasting Unified Model)**. These models integrate primitive hydrostatic and non-hydrostatic atmospheric equations forward in time over 1 to 10 days ($T \in [1..10]$).

While NWP models perform reliably on average, they frequently suffer from **forecast busts**—catastrophic failure events where a model forecast deviates from observed ground truth (or high-resolution reanalysis like ERA5) by a massive margin. 
* **Real-world Impact**: In the Indian subcontinent, forecast busts during the South Asian Monsoon, Western Disturbances in Northern India, or Bay of Bengal tropical cyclogenesis lead to unpredicted flash floods, heatwaves, or missed disaster evacuations.
* **Why Traditional Approaches Fail**:
  * **Ensemble Spread** ($N \approx 20\text{--}50$ perturbed members) measures broad dynamical spread, but ensemble standard deviation correlates poorly with deterministic bust location and often suffers from under-dispersion in extreme synoptic regimes.
  * **Pure AI Weather Models** (e.g., Pangu-Weather, GraphCast, FourCastNet) attempt to *replace* NWP models, but do not diagnose *why* or *where* existing operational NWP runs will fail.

### 1.3 The AETHER-BUST Solution
AETHER-BUST is an **AI-driven meta-analytical reliability layer** running concurrently with operational NWP models. It takes medium-range forecast fields and synoptic atmospheric precursors as inputs, processes them through a deep spatiotemporal neural network (**BustNet**), and outputs:
1. **Spatial Bust Probability Maps** ($P(\text{Bust}) \in [0, 1]$) across a 10-day lead horizon.
2. **Expected Absolute Error Magnitude** ($|F - A|$) for temperature, precipitation, geopotential height, and wind speed.
3. **Explainable AI (XAI) Attribution** using Integrated Gradients and Grad-CAM to reveal which synoptic conditions (e.g., convective instability, vertical wind shear, pressure anomalies) are causing the forecast breakdown.
4. **An Interactive Decision-Support Dashboard** equipped with an LLM-powered Meteorological Copilot (AETHER Chatbot) that can execute UI actions and explain complex atmospheric drivers to disaster management authorities.

---

## 2. Mathematical Formulation & Domain Specification

### 2.1 Spatial Domain & Coordinate Systems
* **Geographical Coverage**: Indian Subcontinent & surrounding oceanic basins (Arabian Sea, Bay of Bengal).
  * Latitude: $\phi \in [6.0^\circ\text{N}, 37.75^\circ\text{N}]$
  * Longitude: $\lambda \in [68.0^\circ\text{E}, 99.75^\circ\text{E}]$
  * Grid Step: $\Delta\phi = \Delta\lambda = 0.25^\circ$
  * Grid Dimension: $H = 128, W = 128$ ($128 \times 128 = 16,384$ spatial grid cells)
* **Orientation Gotcha (Critical)**:
  * **In-memory tensors**: Indexed **South-up** (row index $0 = 6.0^\circ\text{N}$, row index $127 = 37.75^\circ\text{N}$) to match standard Cartesian/NumPy latitude vector progression (`np.linspace(6.0, 37.75, 128)`).
  * **API Responses, Deck.gl Map Layers, and GeoJSON**: Indexed **North-up** (row index $0 = 37.75^\circ\text{N}$). Flipping occurs strictly at the API serialization boundary (`np.flip(array, axis=0)`), never within internal tensor operations.

### 2.2 Temporal Lead Times
* $T = 10$ forecast lead steps representing forecast horizons:
  $$\text{Lead Time } d \in \{1, 2, 3, 4, 5, 6, 7, 8, 9, 10\} \text{ days ahead } (24\text{h to } 240\text{h})$$

### 2.3 Atmospheric Predictor Channels ($C = 10$)
The input tensor $X$ contains 10 synoptically coupled atmospheric variables:
| Channel Index | Code | Description | Physical Unit | Normalization Transform |
|:---:|:---|:---|:---:|:---|
| 0 | `t2m` | 2-meter Surface Temperature | $\text{K}$ or $^\circ\text{C}$ | Standard Z-score $(\cdot - \mu)/\sigma$ |
| 1 | `tp` | Total Precipitation (24-hour accumulation) | $\text{mm}$ | $\log(1 + x)$ followed by Z-score |
| 2 | `z500` | 500 hPa Geopotential Height | $\text{gpm}$ (geopotential meters) | Standard Z-score |
| 3 | `u850` | 850 hPa Zonal Wind Component | $\text{m/s}$ | Standard Z-score |
| 4 | `v850` | 850 hPa Meridional Wind Component | $\text{m/s}$ | Standard Z-score |
| 5 | `ws850` | 850 hPa Total Wind Speed ($\sqrt{u^2 + v^2}$) | $\text{m/s}$ | Standard Z-score |
| 6 | `cape` | Convective Available Potential Energy | $\text{J/kg}$ | Standard Z-score |
| 7 | `mslp` | Mean Sea Level Pressure | $\text{hPa}$ | Standard Z-score |
| 8 | `z500_anom`| 500 hPa Climatological Height Anomaly ($z500 - 5820$) | $\text{gpm}$ | Standard Z-score |
| 9 | `shear_850_250` | Deep-Layer Bulk Wind Shear ($\|\vec{V}_{250} - \vec{V}_{850}\|$) | $\text{m/s}$ | Standard Z-score |

### 2.4 Target Variables & Bust Criteria ($V = 4$)
A forecast is defined to **bust** when the absolute difference between deterministic forecast $F$ and actual analysis $A$ exceeds a pre-established threshold $\tau_v$ (historically calibrated to the 90th percentile of NWP verification errors):
$$\text{Bust Indicator } Y_{b}(t, v, y, x) = \mathbb{I}\left(|F_{t,v}(y, x) - A_{t,v}(y, x)| > \tau_v\right)$$

| Variable ($v$) | Variable Description | Bust Threshold ($\tau_v$) | Confidence Weight ($w_v$) |
|:---|:---|:---:|:---:|
| `t2m` | 2-meter Temperature | $> 3.0^\circ\text{C}$ | $0.25$ |
| `tp` | Total Precipitation | $> 20.0\text{ mm}$ | $0.35$ |
| `z500` | 500 hPa Geopotential Height | $> 60.0\text{ gpm}$ | $0.25$ |
| `ws850` | 850 hPa Wind Speed | $> 5.0\text{ m/s}$ | $0.15$ |

### 2.5 Multi-Variable Confidence Metric
The system computes an overall model confidence score $S_{\text{conf}} \in [0, 1]$ per grid cell and lead time by taking the weighted combination of individual variable error expectations:
$$S_{\text{conf}}(t, y, x) = \exp\left( - \sum_{v=1}^{V} w_v \frac{Y_{e}(t, v, y, x)}{\tau_v} \right)$$
Where $Y_e(t, v, y, x) \approx \mathbb{E}[|F - A|]$ is the predicted error magnitude.

### 2.6 Spatial Blob Clustering & Polygon Detection
* A spatial cluster is identified as a critical alert when bust probability $P(\text{Bust}) \ge \text{BF}_{\text{crit}} = 0.30$.
* Contiguous grid cells are connected via 8-connectivity (connected-component labeling).
* Clusters smaller than $\text{MIN\_BLOB\_CELLS} = 9$ are filtered out as micro-noise.
* Outer boundaries are wrapped in a 2D convex hull to generate GeoJSON Polygons for alert dispatching and map overlays.

---

## 3. System Architecture & High-Level Topology

```
+---------------------------------------------------------------------------------------+
|                                    AETHER-BUST STACK                                  |
+---------------------------------------------------------------------------------------+

      [ Operational NWP / Reanalysis Feeds ]
           (GFS / ECMWF / ERA5 NetCDF)
                       │
                       ▼
         ┌───────────────────────────┐
         │  backend/data/generator   │ ◄─── Synoptic Predictors Coupling
         └─────────────┬─────────────┘
                       │ Normalized Tensors [B, 10, 10, 128, 128]
                       ▼
 ┌────────────────────────────────────────────────────────┐
 │                      BUSTNET ENGINE                    │
 │  ┌──────────────────────────────────────────────────┐  │
 │  │ 4-Stage U-Net Encoder (Spatial Downsampling)     │  │
 │  └──────────────────────────┬───────────────────────┘  │
 │                             ▼                          │
 │  ┌──────────────────────────────────────────────────┐  │
 │  │ ConvLSTM (Spatiotemporal Memory Across T=10 Leads)│  │
 │  └──────────────────────────┬───────────────────────┘  │
 │                             ▼                          │
 │  ┌──────────────────────────────────────────────────┐  │
 │  │ Temporal Causal Self-Attention (8-Head Attention)│  │
 │  └──────────────────────────┬───────────────────────┘  │
 │                             ▼                          │
 │  ┌──────────────────────────────────────────────────┐  │
 │  │ 4-Stage U-Net Decoder (Skip Connections from Enc)│  │
 │  └──────────────┬────────────────────────┬──────────┘  │
 │                 ▼                        ▼             │
 │         Head: Bust Prob          Head: Error Mag       │
 └─────────────────┬────────────────────────┬─────────────┘
                   │                        │
       [ P(Bust) Maps ]           [ Error Maps ]
                   │                        │
                   ├────────────────────────┘
                   ▼
 ┌────────────────────────────────────────────────────────┐
 │               FASTAPI ASYNC BACKEND (Port 8000)        │
 │  • Inference Caching Engine (LRU + Memory Maps)        │
 │  • Spatial Masking & GeoJSON Polygon Clustering       │
 │  • XAI Engine: Captum Integrated Gradients & Grad-CAM  │
 │  • Tile Server & Streaming NetCDF / GeoJSON Exporter   │
 │  • AETHER AI Copilot Agent Loop (Gemini SSE Streaming) │
 └─────────────────┬────────────────────────┬─────────────┘
                   │                        │
                   ▼                        ▼
         ┌───────────────────┐    ┌───────────────────┐
         │  MongoDB (27017)  │    │ Google Gemini API │
         │  5 Collections    │    │ (Copilot Engine)  │
         └───────────────────┘    └───────────────────┘
                   │
                   ▼ HTTP / SSE / REST
 ┌────────────────────────────────────────────────────────┐
 │               REACT OPERATIONAL DASHBOARD (Port 5173)  │
 │  • 3-Column Layout: Controls | Deck.gl Viewport | XAI  │
 │  • Deck.gl Heatmap & Vector Layer Renderer             │
 │  • 10-Day Scrubbing Timeline with Arrow-Key Controls   │
 │  • 10-Day Lead Time Background Preloading Engine       │
 │  • Floating AETHER ChatWidget with Tool Execution Chips│
 └────────────────────────────────────────────────────────┘
```

---

## 4. Machine Learning Deep-Dive (`BustNet`)

The core machine learning architecture is implemented in `backend/app/ml/architecture.py`.

### 4.1 Strict Tensor Contract
* **Input Tensor $X$**: `[B, 10, 10, 128, 128]` (Batch, Lead Time $T$, Channels $C$, Height $H$, Width $W$).
* **Output Dictionaries**:
  * `bust`: `[B, 10, 4, 128, 128]` $\in [0, 1]$ (Sigmoid applied).
  * `error`: `[B, 10, 4, 128, 128]` $\in [0, \infty)$ (ReLU / Softplus linear error).

### 4.2 Module Components
1. **`ConvBlock`**:
   $$\text{Conv2d}(3\times3, \text{pad}=1) \to \text{GroupNorm}(8) \to \text{SiLU} \to \text{Conv2d}(3\times3, \text{pad}=1) \to \text{GroupNorm}(8) \to \text{SiLU}$$
2. **`UNetEncoder`**:
   * Stem: $C(10) \to 64$ ($128 \times 128$)
   * Down 1: MaxPool2d($2\times2$) $\to 128$ ($64 \times 64$)
   * Down 2: MaxPool2d($2\times2$) $\to 256$ ($32 \times 32$)
   * Down 3: MaxPool2d($2\times2$) $\to 256$ ($16 \times 16$)
   * Down 4: MaxPool2d($2\times2$) $\to 256$ ($8 \times 8$ bottleneck)
3. **`ConvLSTMCell`**:
   * Operates at the bottleneck resolution ($8 \times 8$, $256$ channels).
   * Maintains hidden state $h_t$ and cell state $c_t$ over $t = 0 \dots 9$, carrying forward the cumulative error propagation signal.
4. **`TemporalSelfAttention`**:
   * Multihead Attention with 8 heads and embedding dimension $256$.
   * Flattens spatial dimensions into batch tokens: `[B * 64, T=10, 256]`.
   * Applies an **upper-triangular causal attention mask** ($-\infty$ on future tokens) to ensure forecast Day $t$ cannot attend to Day $t+1$.
5. **`UNetDecoder`**:
   * 4-stage upsampling using `ConvTranspose2d` (stride 2) concatenating skip connections $s_4, s_3, s_2, s_1$ from the encoder.
   * Restores output resolution to $128 \times 128$ with $64$ channels.
6. **Output Heads**:
   * `head_bust`: `Conv2d(64, V=4, kernel_size=1)`
   * `head_error`: `Conv2d(64, V=4, kernel_size=1)`

### 4.3 Training & Loss Function (`backend/app/ml/loss.py`)
`MultiTaskBustLoss` optimizes classification and regression concurrently:
$$\mathcal{L}_{\text{total}} = \lambda_{\text{cls}} \mathcal{L}_{\text{BCE}}(Y_{\text{bust}}, Y_{b}^{\text{true}}) + \lambda_{\text{reg}} \mathcal{L}_{\text{Huber}}(Y_{\text{error}}, Y_{e}^{\text{true}})$$
* **Focal/BCE Loss**: Handles extreme class imbalance (forecast busts are rare events, typically $\sim 3\%\text{--}10\%$ of all grid cells).
* **Huber Loss**: Robust regression less sensitive to atmospheric outliers (e.g. extreme tropical cyclone rain spikes).
* **Training Pipeline** (`scripts/train_bustnet.py`):
  * Optimizer: AdamW with OneCycleLR scheduler.
  * Mixed Precision: PyTorch Automatic Mixed Precision (AMP) with `torch.cuda.amp.GradScaler`.
  * Weights & Splits:
    * `bustnet_real_best.pt` (V2): Trained on Cloud Marimo RTX PRO 6000 (`495.3s`, `torch.bfloat16`, Best Macro Val PR-AUC `0.3772`, Best Val Loss `0.5220`) across **350 real GFSv16 + GEFS + ARCO-ERA5 cycles** (`Train: 2021-04–2022-07 incl. Jan–Feb 2022 Winter WD [230]`, `Val: 2022-08–2022-12 [56]`, `Held-Out Test: 2023-01–2023-12 [64]`).
    * `calibration.json`: Constrained 2-parameter per-variable Platt scaling (`a * logit + b`, `a in [0.05, 2.5]`) fitted on the 2022 validation split.
    * `bustnet.onnx`: ONNX opset-17 export (`53.79 MB`) verified for parity (`bust max |diff| = 1.25e-06`).

---

## 5. Explainable AI (XAI) Implementation

Implemented in `backend/app/ml/xai.py`.

### 5.1 Integrated Gradients (Channel Attribution)
To explain *why* a particular cell or region will bust, the system attributes model confidence back to the 10 input atmospheric channels:
$$\text{Attr}_c = (x_c - x'_c) \times \int_0^1 \frac{\partial \text{BustNet}(x' + \alpha(x - x'))}{\partial x_c} d\alpha$$
* **Baseline ($x'$)**: Zero tensor in standardized space (representing climatological average conditions).
* **Critical Optimization**:
  * Default Captum `n_steps=50` over 5D tensor $[1, 10, 10, 128, 128]$ creates 50 unrolled computational graphs, causing immediate host OOM.
  * AETHER-BUST pins `IG_N_STEPS = 8` and `IG_INTERNAL_BATCH_SIZE = 1`, executing gradient accumulation sequentially while tracking convergence delta.
* **Output**:
  * L1-normalized driver scores ($0.0 \dots 1.0$) summing to $1.0$.
  * Signs indicating directionality (`+` indicates elevated values increase bust risk, `-` indicates suppressed values increase bust risk).

### 5.2 Grad-CAM (Spatial Localization)
* Hooks the final decoder convolution block (`model.decoder.conv1`).
* Captures activation maps $[1, 64, 128, 128]$ and backward gradients from the predicted bust score.
* Generates a continuous spatial relevance map $[128, 128] \in [0, 1]$.

### 5.3 Automated Synoptic Narrative Synthesis
Converts top-ranked gradient drivers into natural language meteorological alerts using strictly associative (non-causal) phrasing:
* `z500_anom (+)`: *"A reinforced mid-tropospheric ridge is associated with elevated model divergence."*
* `cape (+)`: *"Elevated convective instability is associated with precipitation-timing uncertainty."*
* `shear_850_250 (+)`: *"Strong deep-layer shear is associated with rapid synoptic evolution and forecast spread."*

---

## 6. Backend & API Services (FastAPI + MongoDB)

### 6.1 Database Schema (MongoDB Collections)
1. **`forecast_runs`**: Stores run ID, initialization timestamps, model provenance, bounding coordinates, and variable metadata.
2. **`bust_detections`**: Stores extracted spatial polygon clusters (GeoJSON), centroid coordinates, peak bust probabilities, and bounding boxes. Indexed with `2dsphere`.
3. **`confidence_evals`**: Stores domain-wide statistical scores (Brier score, F1, mean confidence per variable).
4. **`attributions`**: Caches computed Integrated Gradients attribution vectors per `(run_id, var, lead_time, lat, lon)`.
5. **`telemetry_logs`**: API inference execution times, memory usage, and endpoint access logs.

### 6.2 Key REST Endpoints
| Endpoint | Method | Purpose |
|:---|:---:|:---|
| `/health` | `GET` | Validates API status, MongoDB connection, and PyTorch model loaded in memory |
| `/api/v1/forecast-runs` | `GET` | Lists available forecast cycles with pagination and timestamp filters |
| `/api/v1/bust/detections` | `GET` | Returns GeoJSON FeatureCollection of high-risk polygon clusters for a lead time |
| `/api/v1/bust/tiles/{z}/{x}/{y}` | `GET` | Dynamic raster tile server rendering bust heatmaps directly to Deck.gl |
| `/api/v1/attribution` | `GET` | Returns XAI Integrated Gradients driver breakdown and narrative for coordinate |
| `/api/v1/export` | `GET` | Direct stream download of predictions as either `.geojson` or standard `.netcdf` |
| `/api/v1/chat` | `POST` | Real-time Server-Sent Events (SSE) stream for the AETHER AI Chatbot |

---

## 7. AETHER AI Copilot (Gemini Agent Loop)

Implemented in `backend/app/services/chat_service.py` and `chat_tools.py`.

### 7.1 Architecture & SSE Streaming
The chatbot operates as a continuous agent loop powered by Google's Gemini API (`gemini-2.5-flash`). It uses function calling (tool use) to query internal backend services and issue UI actions to the frontend.

```
User Message ──► FastAPI (/api/v1/chat)
                      │
                      ▼
               Gemini Agent Loop
                      │
         ┌────────────┴────────────┐
         ▼                         ▼
   [ Data Tools ]            [ UI Tools ]
   • get_run_summary         • set_day(day)
   • get_hotspots            • select_point(lat, lon)
   • get_region_stats        • set_layer(layer)
   • get_attribution         • fly_to(lat, lon, zoom)
   • compare_days            • highlight_bbox(bbox)
         │                         │
         └────────────┬────────────┘
                      ▼
          SSE Event Stream Output:
          - data: {"type": "text", "delta": "Analyzing..."}
          - data: {"type": "tool_call", "name": "get_hotspots"}
          - data: {"type": "ui_action", "action": "fly_to", "params": {...}}
                      │
                      ▼
           Frontend Zustand Store (useAppStore.ts)
           (Map moves, layer toggles, XAI opens automatically!)
```

---

## 8. Frontend Operational Dashboard (React + TypeScript)

### 8.1 Modern 3-Column Layout
* **Left Column (Controls & Analytics)**:
  * Variable Toggle: Switch between `t2m`, `tp`, `z500`, `ws850`.
  * Layer Selector: `Bust Probability (p_bust)`, `Expected Error (error)`, `Confidence (confidence)`, `Baseline Comparison (baseline)`.
  * Top Risk Regions: Displays top 5 highest-risk clusters with one-click **Fly-To** camera animation.
  * Data Export Panel: Quick download of current forecast run as `.geojson` or `.netcdf`.
* **Center Viewport (Interactive Geo Spatial Deck.gl Viewport)**:
  * Full-bleed GPU-accelerated Deck.gl canvas overlaid on carto-dark basemaps.
  * Top Alert Banner: Warns of critical probability spikes ($P > 60\%$) and provides an instant "Investigate" jump button.
  * Floating Time Scrubber: Interactive 10-day scrub bar with timeline risk markers.
* **Right Column (XAI & Telemetry Overlay)**:
  * Region Telemetry: Real-time calculation of mean error, max bust probability, and historical baseline comparison.
  * Attribution Waterfall Chart: Visualizes positive and negative driver contributions.
  * Meteorological Narrative Box: Plain English diagnosis of atmospheric causes.

### 8.2 Performance Optimizations
* **10-Day Background Preloading**: When any coordinate or region is selected, React Query immediately initiates non-blocking prefetch queries for lead times 1 through 10. Scrubbing between days is 100% instantaneous with 0ms loading spinners.
* **Global Keyboard Navigation**:
  * `Left / Right Arrow`: Scrub backward / forward across 10-day lead times.
  * `C`: Toggle baseline comparison mode on and off.
  * `Esc`: Close attribution panel and deselect active grid cell.

---

## 9. Gotchas, Quirks, and Critical Lessons Learned

1. **Integrated Gradients CPU Memory Spike**:
   * *Problem*: Captum's default `n_steps=50` expands 5D tensors in RAM, terminating the process with an out-of-memory error.
   * *Solution*: Keep `n_steps=8` and `internal_batch_size=1` with single-sample iteration.
2. **Convex Hull Domain Edge Overflow**:
   * *Problem*: `masking.py` generates convex hulls from cell corners (center $\pm \Delta/2$). Blobs touching domain boundaries produced coordinates outside $6.0^\circ\text{N}\text{--}37.75^\circ\text{N}$, which Pydantic validation rejected with HTTP 422.
   * *Solution*: Strict boundary clamping (`clamp(coord, min, max)`) at the serialization boundary.
3. **South-Up vs North-Up Tensors**:
   * *Problem*: Mathematical array indexing starts at row 0 (South, $6^\circ\text{N}$), but GeoJSON/Deck.gl tiles expect row 0 at the North ($37.75^\circ\text{N}$). Flipping internally broke U-Net skip connection spatial alignment.
   * *Solution*: Maintain South-up internally; flip only at API response export boundaries.
4. **Synthetic Data Generator Correlation Bug (Fixed)**:
   * *Problem*: The initial mock generator used pure random noise independent of the synoptic fields, yielding a near-zero input-to-label correlation ($<0.07$).
   * *Solution*: Rewrote generator to seed from `SEED + sha256(run_id)` and enforce physical atmospheric couplings (CAPE driving precipitation errors, wind shear driving wind busts, geopotential anomalies driving temperature busts). Correlation increased to $>0.25$, and bust rate rises realistically with lead time ($3.3\%$ at Day 1 to $35.7\%$ at Day 10).
5. **Motor Async Mongo Loop Binding**:
   * *Problem*: Pytest asyncio fixtures create a fresh event loop per test; sharing a single Mongo client caused "attached to a different loop" crashes.
   * *Solution*: Create the Motor client per test; keep the heavy BustNet PyTorch model session-scoped.

---

## 10. Strategic Improvement Vectors & Ideas for Next-Gen Development

This section serves as a **launchpad for reviewing AI agents** to evaluate and propose concrete enhancements.

### 10.1 Machine Learning & Modeling Improvements
* [ ] **Multi-Model NWP Ensemble Inputs**: Currently, the system takes a single deterministic NWP run. Adding multi-model input tensors (e.g. GFS + ECMWF + NCUM + ensemble standard deviation as additional channels) would allow BustNet to explicitly learn *disagreement dynamics*.
* [ ] **Physics-Informed Neural Network (PINN) Loss Constraints**: Add thermodynamic conservation constraints to the loss function (e.g., penalizing precipitation errors that violate moisture convergence or geostrophic wind balance).
* [ ] **Temporal Transformer / Cross-Attention**: Replace ConvLSTM with a full Spatiotemporal Neighborhood Attention Transformer (NAT) or Swin-Transformer to capture teleconnection patterns (e.g., El Niño / Indian Ocean Dipole anomalies influencing regional Indian weather).
* [ ] **Extreme Value Loss Calibration**: Implement Extreme Value Loss (EVL) or focal loss with dynamic $\gamma$ weighting to dramatically improve recall on 99th-percentile super-busts (e.g., severe cyclonic storms).

### 10.2 Data Engineering & Live Ingestion
* [ ] **Automated Real-Time Ingestion Pipeline**: Build an automated cron/worker daemon utilizing `ecmwf-api-client` or NOAA NOMADS GRIB2 filter to fetch daily 00Z/12Z GFS operational cycles automatically.
* [ ] **In-Memory GRIB2 / NetCDF4 Decoding**: Replace disk-bound generation with an in-memory decoding pipeline using `cfgrib` and `xarray` to process incoming NWP cycles in under 30 seconds.
* [ ] **Radar & Satellite Data Fusion**: Incorporate INSAT-3D/3DR satellite infrared/water-vapor channels and IMD Doppler Weather Radar (DWR) composite reflectivity as real-time boundary observations.

### 10.3 Explainability & Meteorological Trust
* [ ] **Counterfactual Explanations ("What-If" Analysis)**: Allow meteorologists to interactively adjust an atmospheric slider (e.g., reduce moisture flux by $15\%$) and compute the counterfactual reduction in bust probability in real time.
* [ ] **Synoptic Pattern Clustering**: Group busts into meteorological archetypes (e.g., "Active Monsoon Trough Failure", "Break Monsoon Surge", "Western Disturbance Jet Streak Misalignment").
* [ ] **Polygon-Level Aggregated Attribution**: Extend the attribution API to accept arbitrary GeoJSON polygons (e.g. district/state boundaries) and return area-weighted gradient attribution across entire administrative regions.

### 10.4 Serving & Edge Optimization
* [ ] **ONNX Runtime / TensorRT Acceleration**: Convert PyTorch BustNet to ONNX and deploy with TensorRT execution provider. On GPU, this will reduce 10-day inference from $\sim 1.5\text{s}$ to $< 80\text{ms}$; on CPU, from $\sim 8.3\text{s}$ to $< 950\text{ms}$.
* [ ] **Pre-Tiled Vector Pyramid**: Cache Deck.gl raster and vector tiles on disk/Redis upon completion of an inference run to provide instant sub-10ms pan/zoom performance across the map.

### 10.5 User Experience & Operational Disaster Dispatch
* [ ] **Administrative Shapefile Overlays**: Add administrative boundaries (Indian states, districts, and IMD meteorological subdivisions) to allow civil defense authorities to see risk per administrative jurisdiction.
* [ ] **Automated Automated PDF Briefing Generator**: Create an export button that compiles current lead-time bust risks, high-risk regions, and XAI explanations into a 1-page PDF briefing suitable for National Disaster Management Authority (NDMA) briefings.
* [ ] **Webhook Alert Dispatch**: Support webhook notifications (Slack, Microsoft Teams, Telegram, SMS) triggered automatically when any district's bust probability exceeds $70\%$.
* [ ] **Voice / Multimodal Chatbot Input**: Add Web Speech API integration to allow hands-free voice querying for operational emergency control rooms.

---

## 11. National & Operational Government Readiness Audit & Roadmap

This section addresses the technical requirements, scientific considerations, and roadmap required for operational deployment across Indian meteorological and disaster management institutions (MoES, IMD, NCMRWF, NDMA, SDMAs).

### 11.1 Critical Scientific & Operational Gap Analysis

#### Gap 1: Ground-Truth Data, Real Baselines & Probability Calibration
* **Operational Bust Thresholds vs. Seasonal Percentiles**:
  The system currently flags busts using fixed operational impact thresholds:
  * $\tau_{t2m} = 3.0^\circ\text{C}$ (2-meter temperature)
  * $\tau_{tp} = 20.0\text{ mm/24h}$ (total daily precipitation)
  * $\tau_{z500} = 60.0\text{ gpm}$ (500 hPa geopotential height)
  * $\tau_{ws850} = 5.0\text{ m/s}$ (850 hPa wind speed)
  * *Important Scientific Note*: These fixed thresholds capture high-impact events across the annual cycle. However, a static $20\text{ mm}$ rain threshold fires significantly more often during the Southwest Monsoon (where $20\text{ mm}$ is common) than in the dry post-monsoon season. The planned scientific upgrade will incorporate spatially and seasonally varying climatological 90th-percentiles $\tau_v(s, y, x)$ derived from 30-year IMD/ERA5 climatology.
* **Ground-Truth Data Sources**:
  * Currently, ERA5 reanalysis is utilized as ground truth analysis $A$. While excellent for synoptic fields ($z500, ws850, t2m$), ERA5 precipitation is a model-derived reanalysis output.
  * For operational Indian deployment, precipitation ground truth will transition to **IMD Gridded Daily Rainfall (0.25°)** or **GPM IMERG** satellite-gauge merged observations.
* **Leakage-Free Time-Split Protocol (Executed)**:
  * **Train Set**: `2021-05` to `2022-07` (`172` real GFSv16 + ARCO-ERA5 cycles; NOAA AWS `noaa-gfs-bdp-pds` archive begins `2021-01-01`).
  * **Validation Set**: `2022-08-15` to `2022-12-12` (`44` cycles, separated by a >10-day autocorrelation buffer) — used for early stopping and fitting 2-parameter Platt scaling (`calibration.json`).
  * **Held-out Test Set**: `2023-01-15` to `2023-12-06` (`63` cycles with 100% GEFS ensemble spread coverage, including Cyclones Mocha, Biparjoy, Monsoon Peak Jul 2023, and Cyclone Michaung).
* **Held-Out 2023 Benchmark & Local Evaluation (`scripts/evaluate_model.py`, `eval_2023_report.json`)**:
  Platt scaling eliminated raw Focal-Loss (`alpha=0.75`) over-prediction bias and produced positive Brier Skill Scores (BSS) beating Climatology, Persistence, and GEFS Spread Logistic regression across surface/convective variables:
  * **`tp` (24h Precip > 20mm, base rate `0.0554`)**: Calibrated BustNet PR-AUC `0.4971` (vs GEFS `0.2746`), AUROC `0.8680`, Brier `0.0374`, **BSS `+0.2863`** (vs GEFS `+0.0934`).
  * **`t2m` (2m Temp > 3.0°C, base rate `0.2282`)**: Calibrated BustNet PR-AUC `0.4798` (vs GEFS `0.3991`), AUROC `0.8131`, Brier `0.1477`, **BSS `+0.1614`** (vs GEFS `+0.0895`).
  * **`ws850` (850 hPa Wind > 5.0 m/s, base rate `0.1102`)**: Calibrated BustNet PR-AUC `0.3055` (vs GEFS `0.1103`), AUROC `0.7584`, Brier `0.0889`, **BSS `+0.0930`** (vs GEFS `-0.0045`).
  * **`z500` (500 hPa Height > 60 gpm, base rate `0.0148`)**: Honest limitation — GEFS Spread Logistic (`PR-AUC 0.3036`, `AUROC 0.9684`, `BSS +0.0140`) outperforms BustNet (`PR-AUC 0.0221`, `AUROC 0.5939`, `BSS -0.0076`) because upper-air geopotential variance is smooth and quasi-linear.
  * **2023 Indian Case Studies (Calibrated BustNet)**: Cyclone Mocha (`PR-AUC 0.4887`, `Brier 0.0716`), Cyclone Biparjoy (`0.4400`, `0.0804`), July Monsoon Peak (`0.4815`, `0.0743`), Cyclone Michaung (`0.4621`, `0.0552`).

---

#### Gap 2: Indian Meteorological Hazard Scope
* **Domain Fit**: The $128 \times 128$ grid at $0.25^\circ$ resolution ($[6.0^\circ\text{N}\text{--}37.75^\circ\text{N}, 68.0^\circ\text{E}\text{--}99.75^\circ\text{E}]$) covers the Indian landmass, Arabian Sea, Bay of Bengal, and Himalayan foothills.
* **Synoptic Field Errors vs Cyclone Track/Intensity**:
  * BustNet currently predicts spatial grid errors across atmospheric fields ($ws850, z500, t2m, tp$), which correlate with synoptic steering and storm intensity.
  * It does **not** directly output cyclone center-point track error vectors or central pressure drops. Integrating **IBTrACS / IMD Best Track** data for dedicated cyclone trajectory bust evaluation is scheduled for subsequent phases.
* **Institutional Positioning**:
  * Designed as an operational *meta-diagnostic layer* to complement NCMRWF (NCUM) and IMD (GFS-T1534), providing forecasters with a confidence signal before issuing official alerts.

---

#### Gap 3: Decision-Support Outputs & Standards Compliance
* **Forecast Reliability Index (Distinct from IMD Hazard Warnings)**:
  To avoid misinterpretation with IMD's official meteorological hazard warnings (which denote weather severity), AETHER-BUST outputs a dedicated **Forecast Reliability Index**:
  * 🟢 **High Confidence**: $P(\text{Bust}) < 0.20$ — NWP forecast is highly stable; standard operational guidance.
  * 🟡 **Guarded Confidence**: $0.20 \le P(\text{Bust}) < 0.45$ — Moderate divergence potential; forecaster scrutiny advised.
  * 🟠 **Elevated Uncertainty**: $0.45 \le P(\text{Bust}) < 0.70$ — Significant bust risk; widen ensemble spread guidance.
  * 🔴 **Critical Model Divergence**: $P(\text{Bust}) \ge 0.70$ — High probability of catastrophic model failure; inspect radar/observations.
* **District Aggregations & CAP-v1.2 Export**:
  * Aggregation of grid cell probabilities across Indian district administrative boundaries.
  * Export in OASIS Common Alerting Protocol (CAP-v1.2) XML format for interoperability with national disaster warning systems.

---

#### Gap 4: XAI Scientific Rigor & Convergence
* **Method Roles**:
  * **Integrated Gradients (Captum)**: Authoritative channel importance attribution over the 10 input atmospheric predictors.
  * **Grad-CAM**: Spatial relevance map visualizer on the final decoder layer.
* **Scientific Disclaimers & Convergence**:
  * UI explicitly notes: *"Attributions denote neural network sensitivity to input features and do not imply physical atmospheric causation."*
  * Captum's approximation error delta (`delta = ig.attribute(..., return_convergence_delta=True)`) is tracked to verify numerical integration convergence.
  * Automated narratives use strictly associative phrasing (*"associated with elevated model uncertainty"*).

---

#### Gap 5: Enterprise Governance & AI Safety
* **Role-Based Access**:
  * `Forecaster`: Model diagnostics, raw probability rasters, Integrated Gradients waterfall charts.
  * `Disaster Operations`: District-level summary indices, CAP XML exports, PDF briefings.
* **AI Copilot Guardrails**:
  * The Gemini-powered AETHER Copilot serves strictly as an exploratory assistant for natural-language queries and UI navigation.
  * Deterministic template-based narratives generated directly by `backend/app/ml/xai.py` remain the authoritative, audit-safe output.
* **Deployment Readiness**:
  * Fully containerized stack (`docker-compose.yml`) deployable across on-premises government servers or authorized institutional cloud infrastructure.

---

### 11.2 Phased 30 / 60 / 90 Day Team Execution Roadmap

| Phase | Milestone Objective | Primary Deliverables | Responsible Team Member |
|:---:|:---|:---|:---|
| **Days 1–30**<br>*(SIH Finals & Calibration)* | **Statistical Calibration & Held-Out Benchmark** | • Benchmark BustNet vs GEFS spread baseline (Brier score & PR-AUC)<br>• Held-out validation on 2023 annual cycle (Cyclones Biparjoy, Mocha, Michaung)<br>• Calibrate probability outputs via Temperature Scaling<br>• Deploy ONNX Runtime to drop CPU inference to $<1.0\text{s}$ | **Anvesh Goud** (Team Lead / ML)<br>**Nageshwar Reddy** (ML Engineer) |
| **Days 31–60**<br>*(Agency Integration)* | **Decision Formats & XAI Rigor** | • Implement Forecast Reliability Index (Green/Yellow/Orange/Red)<br>• Add Indian District GeoJSON aggregation boundaries<br>• Implement OASIS Common Alerting Protocol (CAP-v1.2 XML) export<br>• Run randomized-weights sanity checks on Integrated Gradients | **Jathindra Reddy** (Frontend)<br>**Kirti** (UI/UX)<br>**Nomaan Ahmed** (Data Eng) |
| **Days 61–90**<br>*(Production & Pilot)* | **Operational Live Pipeline & Pilot Readiness** | • Automated daily GFS 00Z/12Z live download daemon via NOAA AWS S3<br>• Role-Based Access Control (RBAC) & audit logging in MongoDB<br>• 1-page automated NDMA emergency PDF briefing generator<br>• Containerized deployment validation on institutional cloud infrastructure | **Kashish Hasani** (DevOps)<br>**Nomaan Ahmed** (Data Eng)<br>**Anvesh Goud** (Lead) |

---

## 12. Claims Ledger: Operational Proofs vs. Planned Roadmap

To ensure scientific honesty and transparency before judges and reviewers, every claim regarding system capabilities is cataloged below alongside its verifiable code/command proof or its explicit status as "Not Yet Done (Planned)".

| System Capability / Claim | Actual Status | Proving File / Exact Command |
|:---|:---:|:---|
| **1. Strict Tensor Contract** ($[B, 10, 10, 128, 128] \to [B, 10, 4, 128, 128]$) | **VERIFIED** | `python -m pytest backend/tests/test_shapes.py` (passes) |
| **2. Backend Integration Test Suite (Live MongoDB)** | **VERIFIED (80 Tests)** | `cd backend && python -m pytest tests/ -q` $\to$ **`80 passed, 2 warnings`** (`0` skipped, incl. ONNX serving & deterministic inference tests) |
| **3. Multi-Lead Temporal Causal Self-Attention** | **VERIFIED** | [`backend/app/ml/architecture.py`](file:///d:/anvesh/SIH%20ATHER%20BURST/backend/app/ml/architecture.py) lines 60–81 (upper-triangular causal mask) |
| **4. Integrated Gradients Attribution & Convergence** | **VERIFIED** | `python -m pytest backend/tests/test_xai.py` (L1 normalized to 1.0, degenerate uniform fallback) |
| **5. Associative (Non-Causal) XAI Narrative Synthesis** | **VERIFIED** | [`backend/app/ml/xai.py`](file:///d:/anvesh/SIH%20ATHER%20BURST/backend/app/ml/xai.py) lines 135–150 (associative wording) |
| **6. Fast Regional Bounding-Box Clamping** | **VERIFIED** | `backend/tests/test_api.py` line 158 (`test_bust_probability_bbox_crops`) |
| **7. 10-Day Background Preloading Engine** | **VERIFIED** | [`frontend/src/layout/TopBar.tsx`](file:///d:/anvesh/SIH%20ATHER%20BURST/frontend/src/layout/TopBar.tsx), [`AttributionPanel.tsx`](file:///d:/anvesh/SIH%20ATHER%20BURST/frontend/src/components/xai/AttributionPanel.tsx) (`prefetchQuery` for leads 1–10) |
| **8. Real Data Downloader Scripts** | **VERIFIED** | [`scripts/download_real_data.py`](file:///d:/anvesh/SIH%20ATHER%20BURST/scripts/download_real_data.py) (Copernicus CDS API + NOAA AWS S3 GFS) |
| **9. Live Real GFS Runs & Seed Data** | **VERIFIED** | [`scripts/ingest_real_runs.py`](file:///d:/anvesh/SIH%20ATHER%20BURST/scripts/ingest_real_runs.py) (NOAA S3 `gfs_20261209_12z`, `Cyclone Biparjoy`, `Cyclone Mocha` ingested into MongoDB) + `data/mock_*` |
| **10. Real Multi-Year Trained Weights & Platt Calibration** | **VERIFIED (V2)** | `backend/app/ml/weights/bustnet_real_best.pt` (RTX PRO 6000, 350 cycles incl. Winter WD) + constrained `calibration.json` + `backend/tests/test_phase2.py` |
| **11. ONNX Export, CPU Serving & Parity** | **VERIFIED** | `python scripts/export_onnx.py` $\to$ `bustnet.onnx` (`53.79 MB`, `bust max |diff| = 1.25e-06`) actively served by `InferenceRunner` on CPU |
| **12. Real Held-Out 2023 Evaluation vs Baselines** | **VERIFIED (V2, 64 Cycles)** | `eval_2023_report.json`: `t2m` PR-AUC `0.5320` (BSS `+0.2274`), `tp` `0.5014` (`+0.2890`), `ws850` `0.3697` (`+0.1310`), `z500` `0.1427` (AUROC `0.8211`, BSS `+0.0033`) |
| **13. Dynamic Seasonal 90th-Percentiles $\tau_v(s, y, x)$** | **NOT YET DONE** | *Currently uses fixed operational thresholds ($3^\circ\text{C}, 20\text{ mm}, 60\text{ gpm}, 5\text{ m/s}$). Climatological percentiles planned.* |
| **14. Cyclone Track & Intensity Attribution** | **NOT YET DONE** | *Currently predicts synoptic atmospheric field errors, not IBTrACS/IMD center-point track error vectors.* |
| **15. Common Alerting Protocol (CAP-v1.2 XML) Export** | **VERIFIED** | [`backend/app/services/export_service.py`](file:///d:/anvesh/SIH%20ATHER%20BURST/backend/app/services/export_service.py) (`format=cap`) & `backend/tests/test_phase2.py` |
| **16. Forecast Reliability Index & Indian District Hubs** | **VERIFIED** | `GET /api/v1/reliability-summary` (4-tier non-IMD index) & `GET /api/v1/district-summary` (32 coastal/monsoon/Himalayan hubs; full Survey of India shapefiles planned) |

---

## 13. Quick Reference: File Sitemap

```
├── README.md                           # Public presentation, SIH overview & quick start
├── WORKING_NOTES.md                    # Local developer notes & environment quirks
├── PHASE_LOG.md                        # Verification log of completed build phases
├── PROJECT_CONTEXT.md                  # (This document) Master architecture guide
├── docker-compose.yml                  # Multi-container service definitions
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI entrypoint & router registrations
│   │   ├── config.py                   # Environment configuration & pydantic settings
│   │   ├── constants.py                # Frozen domain constants (H, W, T, C, V, TAU, W_CONF)
│   │   ├── db/                         # MongoDB client, schema validation & indexes
│   │   ├── ml/
│   │   │   ├── architecture.py         # BustNet PyTorch definition (U-Net + ConvLSTM + Attn)
│   │   │   ├── loss.py                 # MultiTaskBustLoss (BCE + Huber)
│   │   │   ├── inference.py            # Inference runner & normalization transforms
│   │   │   ├── calibration.py          # 2-param Platt scaling probability calibration
│   │   │   ├── reliability.py          # 4-tier Forecast Reliability Index (non-IMD)
│   │   │   ├── masking.py              # Connected-component clustering & convex hull builder
│   │   │   ├── xai.py                  # Integrated Gradients, Grad-CAM & narrative generator
│   │   │   └── norm_stats.json         # Fixed climatological mean/std dev for 10 channels
│   │   ├── routers/                    # Health, forecast runs, bust, reliability, attribution, export, chat
│   │   └── services/
│   │       ├── run_service.py          # Core inference orchestration & in-memory caching
│   │       ├── district_service.py     # 32 Indian district hubs grid aggregation
│   │       ├── export_service.py       # NetCDF4, GeoJSON, GeoTIFF & CAP-v1.2 XML pipelines
│   │       ├── chat_service.py         # Gemini SSE agent loop & tool calling executor
│   │       └── chat_tools.py           # Registered data tools & UI action tools
│   └── tests/                          # 80 comprehensive unit & integration tests (incl. Phase 2)
├── frontend/
│   ├── src/
│   │   ├── App.tsx                     # Main dashboard container & keyboard hooks
│   │   ├── store/useAppStore.ts        # Global Zustand state & URL query synchronization
│   │   ├── layout/                     # ThreeColumnLayout, TopBar, BottomStrip
│   │   ├── components/
│   │   │   ├── map/                    # Deck.gl RiskMap & ScrubberBar timeline
│   │   │   ├── controls/               # LayerToggle, VariableToggle, TopRiskRegions, ExportPanel
│   │   │   ├── telemetry/              # RegionTelemetry metric cards & error dials
│   │   │   ├── xai/                    # AttributionPanel, Waterfall chart, DriverBarChart
│   │   │   └── chat/                   # Floating ChatWidget, SSE parser, Tool execution chips
│   │   └── hooks/useKeyboardShortcuts.ts # Global keyboard listeners
└── scripts/
    ├── train_bustnet.py                # Standalone PyTorch training pipeline with AMP
    ├── ingest_real_runs.py             # Live NOAA S3 .idx GFS 10-day ingestion into MongoDB
    ├── export_onnx.py                  # ONNX opset-17 export & CPU parity benchmark
    ├── evaluate_model.py               # Real-data + held-out 2023 baseline benchmark CLI
    ├── seed_mongo.py                   # Database initialization & index provisioning
    ├── stress_test.py                  # Concurrency & latency evaluation script
    └── smoke_e2e.sh                    # Full end-to-end integration test harness
```

