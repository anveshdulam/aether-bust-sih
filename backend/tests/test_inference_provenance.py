"""Unit tests for Phase 8 inference lifecycle, provenance, baseline, and cache invalidation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.constants import C, H, T, TAU, V, VAR_CODES, W
from app.ml.baseline import BaselineDetector
from app.ml.confidence import no_bust_score, weighted_bust_probability
from app.ml.inference import InferenceRunner, ModelLifecycle
from app.services.run_service import RunService


def test_baseline_detector_uses_canonical_var_codes_and_tau():
    det = BaselineDetector()
    for vi, code in enumerate(VAR_CODES):
        assert float(det.thresholds[vi, 0, 0]) == pytest.approx(float(TAU[code]), abs=1e-6)
    res = np.zeros((1, V, H, W), dtype=np.float32)
    res[0, 2, 0, 0] = 65.0  # z500 > 60 gpm
    flags = det.detect_busts(res)
    assert bool(flags[0, 2, 0, 0]) is True
    assert bool(flags[0, 0, 0, 0]) is False
    assert "500hPa Geopotential Height" in det.get_reason(2, 65.0, 60.0)


def test_bust_probability_and_no_bust_score_are_distinct_complements():
    p = np.full((T, V, H, W), 0.25, dtype=np.float32)
    pb = weighted_bust_probability(p)
    nb = no_bust_score(p)
    assert np.allclose(pb + nb, 1.0, atol=1e-6)
    assert np.allclose(pb, 0.25, atol=1e-6)
    assert np.allclose(nb, 0.75, atol=1e-6)


def test_missing_checkpoint_sets_baseline_mode_and_never_triggers_critical(tmp_path: Path):
    runner = InferenceRunner(artifacts_root=tmp_path)
    runner.load(weights_path=str(tmp_path / "does_not_exist.pt"))

    assert runner.lifecycle == ModelLifecycle.BASELINE_MODE
    assert runner.is_loaded is False
    assert runner.checkpoint_verified is False
    assert runner.prediction_source == "MODEL_UNAVAILABLE"

    x = np.ones((1, T, C, H, W), dtype=np.float32) * 100.0
    out = runner.run_tensor(x)
    assert out.severity.max() == 0
    assert out.blobs == []
    assert float(out.bust.max()) == 0.0
    assert float(out.confidence.max()) == 0.0


def test_default_run_id_uses_manifest_init_time_and_rejects_fake_real_label(tmp_path: Path):
    # Create an older verified GFS run, a newer verified GFS run, and a fake '_real' run without manifest
    for rid, manifest in [
        (
            "gfs_20261210_12z",
            {"source": "NOAA_GFS", "init_time": "2026-12-10T12:00:00+00:00", "data_status": "COMPLETE"},
        ),
        (
            "gfs_20261214_12z",
            {"source": "NOAA_GFS", "init_time": "2026-12-14T12:00:00+00:00", "data_status": "COMPLETE"},
        ),
        ("fake_uuid_real", None),
    ]:
        d = tmp_path / rid
        d.mkdir(parents=True)
        np.save(d / "X.npy", np.zeros((1, T, C, H, W), dtype=np.float32))
        if manifest:
            (d / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    settings = Settings(ARTIFACTS_DIR=str(tmp_path), MODEL_WEIGHTS_PATH="")
    svc = RunService(settings)
    assert svc.default_run_id() == "gfs_20261214_12z"

    fake_doc = svc.run_document("fake_uuid_real")
    assert fake_doc["source_model"] == "SYNTHETIC"
    assert fake_doc["data_manifest_verified"] is False

    real_doc = svc.run_document("gfs_20261214_12z")
    assert real_doc["source_model"] == "GFS"
    assert real_doc["data_manifest_verified"] is True
    assert real_doc["init_time"].isoformat().startswith("2026-12-14T12:00:00")


def test_inference_cache_invalidates_when_model_hash_changes(tmp_path: Path):
    rid = "cache_test_run"
    d = tmp_path / rid
    d.mkdir(parents=True)
    np.save(d / "X.npy", np.zeros((1, T, C, H, W), dtype=np.float32))

    runner = InferenceRunner(artifacts_root=tmp_path)
    runner.lifecycle = ModelLifecycle.BASELINE_MODE
    runner.weights_sha256 = "hash_v1"

    runner.run(rid)
    meta1 = json.loads((d / "inference_meta.json").read_text(encoding="utf-8"))
    assert meta1["model_sha256"] == "hash_v1"

    # Change model hash -> cache must miss and rewrite inference_meta.json
    runner.weights_sha256 = "hash_v2"
    runner.run(rid)
    meta2 = json.loads((d / "inference_meta.json").read_text(encoding="utf-8"))
    assert meta2["model_sha256"] == "hash_v2"


def test_default_run_id_ignores_malformed_manifest_and_unverified_dir(tmp_path: Path):
    bad = tmp_path / "zzz_unverified_run"
    bad.mkdir(parents=True)
    np.save(bad / "X.npy", np.zeros((1, T, C, H, W), dtype=np.float32))
    (bad / "run_manifest.json").write_text("{bad json", encoding="utf-8")

    settings = Settings(ARTIFACTS_DIR=str(tmp_path), MODEL_WEIGHTS_PATH="")
    svc = RunService(settings)
    assert svc.default_run_id() == "synthetic_demo_001"


def test_cache_key_changes_when_input_or_manifest_changes(tmp_path: Path):
    rid = "mutable_run"
    d = tmp_path / rid
    d.mkdir(parents=True)
    x_path = d / "X.npy"
    mf_path = d / "run_manifest.json"
    np.save(x_path, np.zeros((1, T, C, H, W), dtype=np.float32))
    mf_path.write_text(json.dumps({"preprocessing_version": "v3.0"}), encoding="utf-8")

    settings = Settings(ARTIFACTS_DIR=str(tmp_path), MODEL_WEIGHTS_PATH="")
    svc = RunService(settings)
    k1 = svc._cache_key(rid)

    np.save(x_path, np.ones((1, T, C, H, W), dtype=np.float32))
    k2 = svc._cache_key(rid)
    assert k1 != k2

    mf_path.write_text(json.dumps({"preprocessing_version": "v3.1"}), encoding="utf-8")
    k3 = svc._cache_key(rid)
    assert k2 != k3
