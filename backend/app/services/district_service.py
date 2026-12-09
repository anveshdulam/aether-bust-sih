"""Indian high-impact district & meteorological basin aggregation service."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from shapely.geometry import Point, box

from app.constants import H, W, lat_vector, lon_vector
from app.ml.reliability import classify_fri

# Curated high-impact Indian cyclone, monsoon flood, Himalayan cloudburst & heatwave hubs.
# Bounds represent district / coastal impact footprints on the 0.25-deg national grid.
INDIA_DISTRICTS: tuple[dict, ...] = (
    {"id": "od-puri", "district": "Puri", "state": "Odisha", "basin": "Bay of Bengal Coast", "lat": 19.81, "lon": 85.83, "r": 0.45},
    {"id": "od-balasore", "district": "Balasore", "state": "Odisha", "basin": "Bay of Bengal Coast", "lat": 21.49, "lon": 86.93, "r": 0.45},
    {"id": "od-jagatsinghpur", "district": "Jagatsinghpur", "state": "Odisha", "basin": "Bay of Bengal Coast", "lat": 20.25, "lon": 86.17, "r": 0.40},
    {"id": "od-ganjam", "district": "Ganjam", "state": "Odisha", "basin": "Bay of Bengal Coast", "lat": 19.38, "lon": 84.88, "r": 0.45},
    {"id": "wb-s24p", "district": "South 24 Parganas", "state": "West Bengal", "basin": "Sundarbans Delta", "lat": 22.15, "lon": 88.45, "r": 0.55},
    {"id": "ap-visakhapatnam", "district": "Visakhapatnam", "state": "Andhra Pradesh", "basin": "Bay of Bengal Coast", "lat": 17.69, "lon": 83.22, "r": 0.45},
    {"id": "ap-kakinada", "district": "Kakinada", "state": "Andhra Pradesh", "basin": "Godavari Delta", "lat": 16.99, "lon": 82.25, "r": 0.45},
    {"id": "ap-nellore", "district": "Nellore", "state": "Andhra Pradesh", "basin": "South Coastal AP", "lat": 14.44, "lon": 79.99, "r": 0.45},
    {"id": "tn-chennai", "district": "Chennai", "state": "Tamil Nadu", "basin": "Coromandel Coast", "lat": 13.08, "lon": 80.27, "r": 0.40},
    {"id": "tn-nagapattinam", "district": "Nagapattinam", "state": "Tamil Nadu", "basin": "Cauvery Delta", "lat": 10.77, "lon": 79.84, "r": 0.40},
    {"id": "gj-kachchh", "district": "Kachchh (Bhuj)", "state": "Gujarat", "basin": "Arabian Sea North", "lat": 23.25, "lon": 69.67, "r": 0.70},
    {"id": "gj-jamnagar", "district": "Jamnagar", "state": "Gujarat", "basin": "Saurashtra Coast", "lat": 22.47, "lon": 70.07, "r": 0.45},
    {"id": "gj-porbandar", "district": "Porbandar", "state": "Gujarat", "basin": "Saurashtra Coast", "lat": 21.64, "lon": 69.63, "r": 0.40},
    {"id": "gj-veraval", "district": "Gir Somnath", "state": "Gujarat", "basin": "Saurashtra Coast", "lat": 20.91, "lon": 70.37, "r": 0.40},
    {"id": "mh-mumbai", "district": "Mumbai", "state": "Maharashtra", "basin": "Konkan Coast", "lat": 19.08, "lon": 72.88, "r": 0.40},
    {"id": "mh-ratnagiri", "district": "Ratnagiri", "state": "Maharashtra", "basin": "Konkan Coast", "lat": 16.99, "lon": 73.31, "r": 0.45},
    {"id": "kl-kochi", "district": "Ernakulam (Kochi)", "state": "Kerala", "basin": "Malabar Coast", "lat": 9.93, "lon": 76.27, "r": 0.40},
    {"id": "kl-wayanad", "district": "Wayanad", "state": "Kerala", "basin": "Western Ghats", "lat": 11.69, "lon": 76.13, "r": 0.40},
    {"id": "uk-dehradun", "district": "Dehradun", "state": "Uttarakhand", "basin": "Western Himalayas", "lat": 30.32, "lon": 78.03, "r": 0.45},
    {"id": "uk-chamoli", "district": "Chamoli", "state": "Uttarakhand", "basin": "Western Himalayas", "lat": 30.40, "lon": 79.32, "r": 0.45},
    {"id": "hp-shimla", "district": "Shimla", "state": "Himachal Pradesh", "basin": "Western Himalayas", "lat": 31.10, "lon": 77.17, "r": 0.45},
    {"id": "jk-srinagar", "district": "Srinagar", "state": "Jammu & Kashmir", "basin": "Western Disturbance Belt", "lat": 34.08, "lon": 74.80, "r": 0.50},
    {"id": "la-leh", "district": "Leh", "state": "Ladakh", "basin": "Trans-Himalayas", "lat": 34.15, "lon": 77.58, "r": 0.60},
    {"id": "sk-gangtok", "district": "Gangtok", "state": "Sikkim", "basin": "Eastern Himalayas", "lat": 27.33, "lon": 88.61, "r": 0.40},
    {"id": "as-guwahati", "district": "Kamrup Metro (Guwahati)", "state": "Assam", "basin": "Brahmaputra Valley", "lat": 26.14, "lon": 91.74, "r": 0.45},
    {"id": "br-patna", "district": "Patna", "state": "Bihar", "basin": "Gangetic Plain", "lat": 25.59, "lon": 85.14, "r": 0.45},
    {"id": "up-prayagraj", "district": "Prayagraj", "state": "Uttar Pradesh", "basin": "Gangetic Plain", "lat": 25.44, "lon": 81.85, "r": 0.45},
    {"id": "dl-delhi", "district": "New Delhi", "state": "Delhi NCR", "basin": "North India Plain", "lat": 28.61, "lon": 77.21, "r": 0.40},
    {"id": "rj-jaipur", "district": "Jaipur", "state": "Rajasthan", "basin": "Northwest Arid/Heat", "lat": 26.91, "lon": 75.79, "r": 0.50},
    {"id": "mp-bhopal", "district": "Bhopal", "state": "Madhya Pradesh", "basin": "Central Monsoon Core", "lat": 23.26, "lon": 77.41, "r": 0.50},
    {"id": "mh-nagpur", "district": "Nagpur", "state": "Maharashtra", "basin": "Vidarbha Heat/Monsoon", "lat": 21.15, "lon": 79.09, "r": 0.50},
    {"id": "ka-bengaluru", "district": "Bengaluru Urban", "state": "Karnataka", "basin": "Deccan Plateau", "lat": 12.97, "lon": 77.59, "r": 0.45},
)


@lru_cache(maxsize=1)
def _district_masks() -> list[tuple[dict, np.ndarray]]:
    """Precompute boolean [H, W] south-up shapely polygon masks for all registered districts."""
    lats = lat_vector()
    lons = lon_vector()
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    points = [Point(float(lon_grid[i, j]), float(lat_grid[i, j])) for i in range(H) for j in range(W)]

    compiled = []
    for d in INDIA_DISTRICTS:
        poly = Point(d["lon"], d["lat"]).buffer(d["r"])
        minx, miny, maxx, maxy = poly.bounds
        bbox_poly = box(minx, miny, maxx, maxy)
        mask = np.zeros((H, W), dtype=bool)
        for idx_p, pt in enumerate(points):
            if bbox_poly.contains(pt) and poly.contains(pt):
                mask[idx_p // W, idx_p % W] = True
        if not mask.any():
            i = int(np.argmin(np.abs(lats - d["lat"])))
            j = int(np.argmin(np.abs(lons - d["lon"])))
            mask[i, j] = True
        compiled.append((d, mask))
    return compiled


def summarize_districts(
    p_bust_grid: np.ndarray,
    confidence_grid: np.ndarray,
    error_grid: np.ndarray,
) -> list[dict]:
    """Aggregate south-up [128, 128] raster metrics across registered Indian districts."""
    p_arr = np.clip(np.asarray(p_bust_grid, dtype=np.float32), 0.0, 1.0)
    c_arr = np.asarray(confidence_grid, dtype=np.float32)
    e_arr = np.asarray(error_grid, dtype=np.float32)
    scale_conf = 100.0 if (c_arr.size and float(c_arr.max()) <= 1.0) else 1.0

    rows = []
    for meta, mask in _district_masks():
        p_vals = p_arr[mask]
        c_vals = c_arr[mask] * scale_conf
        e_vals = e_arr[mask]
        peak_p = float(p_vals.max())
        mean_p = float(p_vals.mean())
        mean_c = float(np.clip(c_vals.mean(), 0.0, 100.0))
        mean_e = float(e_vals.mean())
        fri = classify_fri(peak_p)

        rows.append(
            {
                "id": meta["id"],
                "district": meta["district"],
                "state": meta["state"],
                "basin": meta["basin"],
                "lat": meta["lat"],
                "lon": meta["lon"],
                "n_cells": int(mask.sum()),
                "peak_p_bust": round(peak_p, 4),
                "mean_p_bust": round(mean_p, 4),
                "mean_confidence": round(mean_c, 2),
                "mean_expected_error": round(mean_e, 3),
                "fri_code": fri["code"],
                "fri_label": fri["label"],
                "fri_color": fri["color"],
                "guidance": fri["guidance"],
            }
        )

    rows.sort(key=lambda r: (r["peak_p_bust"], r["mean_p_bust"]), reverse=True)
    return rows
