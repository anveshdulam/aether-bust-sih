"""Unit tests for Phase 9 XAI guards, device helper, IG steps, and non-causal phrasing."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.config import Settings
from app.ml.inference import InferenceRunner, ModelLifecycle
from app.ml.xai import IG_N_STEPS, _model_device, narrative
from app.services.run_service import API_IG_STEPS, ExplainabilityUnavailableError, RunService


def test_xai_refuses_to_run_without_verified_checkpoint(tmp_path: Path):
    runner = InferenceRunner(artifacts_root=tmp_path)
    runner.lifecycle = ModelLifecycle.BASELINE_MODE
    runner.checkpoint_verified = False
    settings = Settings(ARTIFACTS_DIR=str(tmp_path), MODEL_WEIGHTS_PATH="")
    svc = RunService(settings, runner=runner)

    with pytest.raises(ExplainabilityUnavailableError, match="verified trained BustNet checkpoint"):
        svc.attribution("any_run", "t2m", 1, 20.0, 80.0)


def test_api_ig_steps_matches_meaningful_default():
    assert API_IG_STEPS >= 8
    assert API_IG_STEPS == IG_N_STEPS


def test_model_device_and_non_causal_narrative():
    m = torch.nn.Linear(4, 2)
    assert _model_device(m).type == "cpu"

    text = narrative(
        3,
        "2m Temperature",
        "20.00N/80.00E",
        [
            {"code": "z500_anom", "score": 0.45, "sign": "+"},
            {"code": "t2m", "score": 0.25, "sign": "-"},
        ],
    )
    assert "not physical causality" in text
    assert "fixed offset" in text
    assert "z500_anom" in text
