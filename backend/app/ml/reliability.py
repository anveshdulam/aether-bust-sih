"""Forecast Reliability Index (FRI) tier mapping.

Explicitly separated from official IMD severe-weather hazard colors: FRI
communicates NWP model forecast confidence/reliability to forecasters and
disaster operations, NOT meteorological hazard severity.
"""

from __future__ import annotations

import numpy as np

FRI_DISCLAIMER = (
    "Forecast Reliability Index denotes NWP model uncertainty, "
    "not an official IMD weather hazard warning."
)

FRI_TIERS = (
    {
        "code": "HIGH_CONFIDENCE",
        "label": "High Confidence",
        "color": "#10b981",
        "min_p": 0.0,
        "max_p": 0.20,
        "cap_severity": "Minor",
        "guidance": "NWP forecast stable; standard operational workflow.",
    },
    {
        "code": "GUARDED",
        "label": "Guarded Confidence",
        "color": "#eab308",
        "min_p": 0.20,
        "max_p": 0.45,
        "cap_severity": "Moderate",
        "guidance": "Moderate divergence potential; cross-check ensemble members.",
    },
    {
        "code": "ELEVATED_UNCERTAINTY",
        "label": "Elevated Uncertainty",
        "color": "#f97316",
        "min_p": 0.45,
        "max_p": 0.70,
        "cap_severity": "Severe",
        "guidance": "Significant bust risk; widen warning windows and inspect synoptic drivers.",
    },
    {
        "code": "CRITICAL_DIVERGENCE",
        "label": "Critical Divergence",
        "color": "#ef4444",
        "min_p": 0.70,
        "max_p": 1.01,
        "cap_severity": "Extreme",
        "guidance": "High risk of catastrophic NWP failure; prioritize radar, satellite, and nowcasting.",
    },
)


def classify_fri(p_bust: float) -> dict:
    """Return the Forecast Reliability Index tier metadata for a bust probability in [0, 1]."""
    p = float(np.clip(p_bust, 0.0, 1.0))
    for tier in FRI_TIERS:
        if tier["min_p"] <= p < tier["max_p"]:
            return dict(tier)
    return dict(FRI_TIERS[-1])


def summarize_fri_grid(p_bust_grid: np.ndarray) -> dict:
    """Summarize Forecast Reliability Index distribution across a 2D [H, W] probability grid."""
    arr = np.clip(np.asarray(p_bust_grid, dtype=np.float32), 0.0, 1.0)
    total = max(int(arr.size), 1)
    tier_counts = {}
    for tier in FRI_TIERS:
        if tier["max_p"] > 1.0:
            cnt = int((arr >= tier["min_p"]).sum())
        else:
            cnt = int(((arr >= tier["min_p"]) & (arr < tier["max_p"])).sum())
        tier_counts[tier["code"]] = {
            "label": tier["label"],
            "color": tier["color"],
            "cells": cnt,
            "pct": round(100.0 * cnt / total, 2),
        }

    peak_p = float(arr.max()) if arr.size else 0.0
    mean_p = float(arr.mean()) if arr.size else 0.0
    p95_p = float(np.percentile(arr, 95)) if arr.size else 0.0
    dominant = classify_fri(p95_p)

    return {
        "dominant_tier": dominant["code"],
        "dominant_label": dominant["label"],
        "dominant_color": dominant["color"],
        "guidance": dominant["guidance"],
        "peak_p_bust": round(peak_p, 4),
        "p95_p_bust": round(p95_p, 4),
        "mean_p_bust": round(mean_p, 4),
        "tiers": tier_counts,
        "disclaimer": FRI_DISCLAIMER,
    }
