# AETHER-BUST Scientific Target & Feature Contract (Phase 3)

## 1. Target Framing: GFS-vs-ERA5 Verification Discrepancy
- The target learned by BustNet is **GFS-vs-ERA5 verification discrepancy**, **not** exact point-station ground truth.
- ERA5 (`0.25°` reanalysis) is a high-quality global assimilation reference, but it smooths localized convective peaks, orographic extremes, and sparse-observation Himalayan/oceanic regimes.
- Independent validation against IMD gridded rainfall/temperature observations, station networks, and Doppler radar remains recommended as an external verification check.

## 2. Feature & Target Schemas (Single Source of Truth)
- **Input schema (`C=10`):** [`backend/app/ml/feature_schema.json`](../backend/app/ml/feature_schema.json) (`schema_version: c10_v1`)
- **Output/target schema (`V=4`):** [`backend/app/ml/target_schema.json`](../backend/app/ml/target_schema.json) (`schema_version: v4_gfs_era5_v1`)
- **Validator:** [`backend/app/ml/schema.py`](../backend/app/ml/schema.py) (`assert_schema_matches_constants()`)

### Important Clarification on `z500_anom` (Channel 8)
- Channel 8 computes `z500 - 5820.0 gpm`.
- Because it subtracts a **single fixed reference value** (`5820.0`), it is a **fixed-reference height offset (`z500_offset_5820`)**, **not** a latitude/longitude/day-of-year climatological anomaly.
- The legacy wire key `z500_anom` is retained strictly for V2 checkpoint and MongoDB `$jsonSchema` enum compatibility; any replacement with a true seasonal climatology requires a bumped `feature_schema_version`, updated inference preprocessing, and a full retrain.

## 3. Signed vs Absolute Error Definitions
- `signed_error = forecast - verification` (preserves warm/cold, wet/dry, high/low bias diagnostics)
- `absolute_error = abs(signed_error)` (BustNet regression head target `Ye_true`)
- `bust_indicator = I(absolute_error > tau_v)` (BustNet classification head target `Yb_true`)

## 4. Primary Thresholds & Planned Sensitivity Sweep (Phase 4)
| Variable | Input Index | Units | Primary `tau_v` | Sensitivity Sweep | Confidence Weight `w_v` |
|---|---:|---|---:|---|---:|
| `t2m` | 0 | K (diff == °C) | `3.0` | `2.0, 3.0, 4.0` | `0.25` |
| `tp` | 1 | mm/24h | `20.0` | `10.0, 20.0, 35.0` | `0.35` |
| `z500` | 2 | gpm | `60.0` | `40.0, 60.0, 80.0` | `0.25` |
| `ws850` | 5 | m/s | `5.0` | `3.5, 5.0, 7.0` | `0.15` |

## 5. Orientation & Valid-Time Contract
- **In-memory tensors:** South-up `[128, 128]` (`row 0 = 6.0°N`, `row 127 = 37.75°N`).
- **API / GeoJSON / Deck.gl:** North-up `[128, 128]` (flipped strictly at API serialization boundary).
- **Valid time:** For lead day `d ∈ {1..10}`, `valid_time_utc = init_time_utc + 24*d hours`; `tp` covers the 24-hour accumulation ending at `valid_time_utc`.
