"""Artifact integrity verification and safe checkpoint resolution (Phase 7)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

_DEFAULT_MANIFEST = Path(__file__).resolve().parents[3] / "remediation" / "model_release" / "artifact_manifest.json"


class ArtifactIntegrityError(ValueError):
    """Raised when a model artifact is missing, unreadable, or fails SHA-256 verification."""


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    p = Path(path)
    if not p.is_file():
        raise ArtifactIntegrityError(f"Artifact file not found: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: str | Path, expected_sha256: str) -> str:
    """Verify file SHA-256 matches `expected_sha256` (case-insensitive); return computed digest."""
    expected = expected_sha256.strip().lower()
    if not expected:
        raise ArtifactIntegrityError("Expected SHA-256 digest must be non-empty")
    actual = compute_sha256(path)
    if actual != expected:
        raise ArtifactIntegrityError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def resolve_artifact_path(raw_path: str | Path, backend_root: Path) -> Path:
    """Resolve explicit absolute or repo-relative artifact paths safely (local & Docker)."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    # Prefer repo root relative path locally; fall back to backend-relative path inside Docker (/app).
    repo_candidate = backend_root.parent / p
    if repo_candidate.exists():
        return repo_candidate
    backend_candidate = backend_root / p
    if backend_candidate.exists():
        return backend_candidate
    # Strip leading "backend/" when running inside container where backend/ is mounted at /app
    parts = p.parts
    if parts and parts[0] == "backend":
        stripped = backend_root / Path(*parts[1:])
        if stripped.exists():
            return stripped
    return repo_candidate


def load_release_manifest(path: Path = _DEFAULT_MANIFEST) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
