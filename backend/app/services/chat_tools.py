"""Single source of truth for AETHER Analyst Gemini tool schemas and handler registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# Data Tools (signatures & docstrings generate Gemini function-calling schemas)


def get_run_summary(run_id: str) -> dict:
    """Returns basic metadata about a forecast run: grid size, lead days, channels, and provenance."""
    raise RuntimeError("Schema-only stub; dispatch through build_tool_registry().")


def get_hotspots(run_id: str, day: int, top_k: int, threshold: float) -> list:
    """Finds the highest risk areas (bust probability hotspots) for a given lead time day."""
    raise RuntimeError("Schema-only stub; dispatch through build_tool_registry().")


def get_region_stats(run_id: str, day: int, bbox: list[float]) -> dict:
    """Calculates statistics (mean, max, percentiles) of bust probability and error magnitude in a bounding box [lon_min, lat_min, lon_max, lat_max]."""
    raise RuntimeError("Schema-only stub; dispatch through build_tool_registry().")


def get_attribution(run_id: str, lat: float, lon: float, day: int) -> dict:
    """Uses Integrated Gradients XAI to find model-input attribution drivers at a specific coordinate (sensitivity, not physical causality)."""
    raise RuntimeError("Schema-only stub; dispatch through build_tool_registry().")


def compare_days(run_id: str, day_a: int, day_b: int) -> dict:
    """Compares actual BustNet bust probabilities between two lead time days to report how risk changes."""
    raise RuntimeError("Schema-only stub; dispatch through build_tool_registry().")


# UI-Action Tools (return payload intercepted by ChatAgent to emit SSE ui_action events)


def set_day(day: int) -> dict:
    """Changes the UI map to show predictions for a specific lead time day (1 to 10)."""
    return {"_ui_action": "set_day", "params": {"day": day}}


def select_point(lat: float, lon: float) -> dict:
    """Selects a specific latitude and longitude point on the map, opening the XAI panel."""
    return {"_ui_action": "select_point", "params": {"lat": lat, "lon": lon}}


def set_layer(layer: str) -> dict:
    """Changes the map layer. Valid values are 'p_bust', 'error', 'confidence'."""
    return {"_ui_action": "set_layer", "params": {"layer": layer}}


def highlight_bbox(bbox: list[float]) -> dict:
    """Draws a highlighted bounding box on the map. Format: [lon_min, lat_min, lon_max, lat_max]."""
    return {"_ui_action": "highlight_bbox", "params": {"bbox": bbox}}


def fly_to(lat: float, lon: float, zoom: float) -> dict:
    """Pans and zooms the map camera to a specific latitude and longitude coordinate."""
    return {"_ui_action": "fly_to", "params": {"lat": lat, "lon": lon, "zoom": zoom}}


DATA_TOOL_SCHEMAS: tuple[Callable[..., Any], ...] = (
    get_run_summary,
    get_hotspots,
    get_region_stats,
    get_attribution,
    compare_days,
)

UI_TOOL_SCHEMAS: tuple[Callable[..., Any], ...] = (
    set_day,
    select_point,
    set_layer,
    highlight_bbox,
    fly_to,
)

ALL_TOOL_SCHEMAS: tuple[Callable[..., Any], ...] = DATA_TOOL_SCHEMAS + UI_TOOL_SCHEMAS


def build_tool_registry(
    agent: Any,
    *,
    default_run_id: str,
    default_day: int,
) -> dict[str, Callable[[dict[str, Any]], Any]]:
    """Build centralized name -> handler map covering every function in ALL_TOOL_SCHEMAS."""
    return {
        "get_run_summary": lambda args: agent._get_run_summary(
            str(args.get("run_id") or default_run_id)
        ),
        "get_hotspots": lambda args: agent._get_hotspots(
            str(args.get("run_id") or default_run_id),
            int(args.get("day", default_day)),
            int(args.get("top_k", 5)),
            float(args.get("threshold", 0.3)),
        ),
        "get_region_stats": lambda args: agent._get_region_stats(
            str(args.get("run_id") or default_run_id),
            int(args.get("day", default_day)),
            list(args.get("bbox", [68.0, 6.0, 99.75, 37.75])),
        ),
        "get_attribution": lambda args: agent._get_attribution(
            str(args.get("run_id") or default_run_id),
            float(args["lat"]),
            float(args["lon"]),
            int(args.get("day", default_day)),
        ),
        "compare_days": lambda args: agent._compare_days(
            str(args.get("run_id") or default_run_id),
            int(args["day_a"]),
            int(args["day_b"]),
            args.get("bbox"),
        ),
        "set_day": lambda args: set_day(int(args["day"])),
        "select_point": lambda args: select_point(float(args["lat"]), float(args["lon"])),
        "set_layer": lambda args: set_layer(str(args["layer"])),
        "highlight_bbox": lambda args: highlight_bbox(list(args["bbox"])),
        "fly_to": lambda args: fly_to(
            float(args["lat"]),
            float(args["lon"]),
            float(args.get("zoom", 6.0)),
        ),
    }
