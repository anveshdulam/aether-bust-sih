"""Unit tests for Phase 10 chatbot tool correctness and runtime provenance."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app.constants import H, T, V, W
from app.services.chat_service import ChatAgent, EXPLAINABILITY_MIN_PROB


class _StubRunner:
    def status_dict(self):
        return {
            "model_loaded": False,
            "lifecycle": "BASELINE_MODE",
            "checkpoint_verified": False,
            "weights_sha256": None,
            "calibration_loaded": False,
            "prediction_source": "MODEL_UNAVAILABLE",
        }


class _StubSvc:
    def __init__(self, bust: np.ndarray, error: np.ndarray):
        self.runner = _StubRunner()
        self._res = SimpleNamespace(bust=bust, error=error)

    def get_result(self, run_id: str):
        return self._res

    def run_document(self, run_id: str):
        return {
            "run_id": run_id,
            "source_model": "GFS",
            "data_manifest_verified": True,
            "init_time": datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc),
            "grid": {},
            "n_lead_times": T,
            "variables": ["t2m", "tp", "z500", "ws850"],
        }

    def attribution(self, *args, **kwargs):
        raise AssertionError("XAI should not be invoked below min-risk threshold")


def test_compare_days_uses_real_arrays_not_day_order():
    bust = np.zeros((T, V, H, W), dtype=np.float32)
    err = np.zeros((T, V, H, W), dtype=np.float32)
    bust[0] = 0.70  # Day 1 higher than Day 5!
    bust[4] = 0.15
    agent = ChatAgent(_StubSvc(bust, err), client=None)

    cmp = agent._compare_days("r1", day_a=1, day_b=5)
    assert cmp["trend"] == "decreasing"
    assert cmp["delta_mean"] == pytest.approx(-0.55, abs=1e-4)
    assert cmp["by_variable"]["t2m"]["day_a_mean"] == pytest.approx(0.70, abs=1e-4)
    assert cmp["by_variable"]["t2m"]["day_b_mean"] == pytest.approx(0.15, abs=1e-4)


def test_region_stats_returns_full_metrics_and_attribution_min_risk_gate():
    bust = np.zeros((T, V, H, W), dtype=np.float32)
    err = np.full((T, V, H, W), 2.5, dtype=np.float32)
    bust[1, 1] = 0.05  # Below EXPLAINABILITY_MIN_PROB
    bust[2, 0, 10:20, 10:20] = 0.80
    err[2, 0, 10:20, 10:20] = 6.0

    agent = ChatAgent(_StubSvc(bust, err), client=None)
    stats = agent._get_region_stats("r1", day=3, bbox=[68.0, 6.0, 99.75, 37.75])
    assert stats["max_bust_probability"] == pytest.approx(0.80, abs=1e-4)
    assert "mean_bust_probability" in stats
    assert "p95_bust_probability" in stats
    assert stats["predicted_error_max"] == pytest.approx(6.0, abs=1e-4)
    assert stats["high_risk_cell_count"] == 100
    assert "t2m" in stats["by_variable"]

    # Below threshold -> XAI must be gated cleanly
    attr = agent._get_attribution("r1", lat=20.0, lon=80.0, day=2)
    assert attr["available"] is False
    assert attr["threshold"] == EXPLAINABILITY_MIN_PROB


def test_provenance_uses_runtime_status_not_config_substring():
    bust = np.zeros((T, V, H, W), dtype=np.float32)
    err = np.zeros((T, V, H, W), dtype=np.float32)
    agent = ChatAgent(_StubSvc(bust, err), client=None)
    prov = agent._get_provenance("gfs_20261214_12z")
    assert "NOT loaded" in prov
    assert "BASELINE_MODE" in prov
    assert "Verified NOAA GFS cycle" in prov


def test_tool_registry_matches_all_gemini_schemas():
    from app.services import chat_tools

    bust = np.zeros((T, V, H, W), dtype=np.float32)
    err = np.zeros((T, V, H, W), dtype=np.float32)
    agent = ChatAgent(_StubSvc(bust, err), client=None)
    registry = chat_tools.build_tool_registry(agent, default_run_id="r1", default_day=1)
    schema_names = {fn.__name__ for fn in chat_tools.ALL_TOOL_SCHEMAS}
    assert set(registry.keys()) == schema_names
    assert registry["set_day"]({"day": 4}) == {"_ui_action": "set_day", "params": {"day": 4}}
