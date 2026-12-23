"""Unit tests for Phase 7 artifact integrity verification and path resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.ml.artifacts_manifest import (
    ArtifactIntegrityError,
    compute_sha256,
    load_release_manifest,
    resolve_artifact_path,
    verify_sha256,
)


def test_sha256_verify_passes_and_rejects_tampering(tmp_path: Path):
    f = tmp_path / "dummy.pt"
    f.write_bytes(b"aether-bust-test-bytes")
    digest = compute_sha256(f)
    assert verify_sha256(f, digest) == digest
    assert verify_sha256(f, digest.upper()) == digest
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        verify_sha256(f, "0" * 64)


def test_resolve_artifact_path_handles_local_and_docker_layout(tmp_path: Path):
    # Simulate Docker /app layout where weights are at /app/app/ml/weights/bustnet_real_best.pt
    backend_root = tmp_path / "app"
    w = backend_root / "app" / "ml" / "weights" / "bustnet_real_best.pt"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"ok")

    # Explicit absolute path wins
    assert resolve_artifact_path(w, backend_root) == w
    # Leading "backend/" resolves cleanly inside Docker layout
    assert resolve_artifact_path("backend/app/ml/weights/bustnet_real_best.pt", backend_root) == w


def test_release_manifest_lists_required_v2_frozen_files():
    manifest = load_release_manifest()
    assert "bustnet_real_best.pt" in manifest["artifacts"]
    assert "calibration.json" in manifest["artifacts"]
    assert "eval_2023_report.json" in manifest["artifacts"]
    assert manifest["docker_paths"]["MODEL_WEIGHTS_PATH"] == "/app/app/ml/weights/bustnet_real_best.pt"
