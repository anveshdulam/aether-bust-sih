"""Dataset split leakage guards, versioned cycle cache manifests, and atomic staging (Phase 2)."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from app.constants import C, H, T, V, VAR_CODES, W

PREPROCESSING_VERSION = "v3.0"
FEATURE_SCHEMA_VERSION = "c10_v1"
TARGET_SCHEMA_VERSION = "v4_gfs_era5_v1"
REQUIRED_SPLITS: tuple[str, ...] = ("train", "val", "calibration", "test")
EXPECTED_CYCLE_SHAPES: dict[str, tuple[int, ...]] = {
    "X.npy": (T, C, H, W),
    "Yb_true.npy": (T, V, H, W),
    "Ye_true.npy": (T, V, H, W),
    "Y_truth.npy": (T, V, H, W),
}


class DatasetIntegrityError(ValueError):
    """Raised when splits leak, overlap, are empty, or cache contents fail validation."""


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_split_base_rates(
    yb_arrays: Sequence[np.ndarray],
    var_codes: tuple[str, ...] = VAR_CODES,
) -> dict[str, float]:
    """Compute positive bust prevalence strictly from one split's `Yb_true` arrays."""
    if not yb_arrays:
        raise DatasetIntegrityError("Cannot compute base rates from an empty split.")
    pos = np.zeros(len(var_codes), dtype=np.float64)
    total = 0
    for arr in yb_arrays:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim != 4 or a.shape[1] != len(var_codes):
            raise DatasetIntegrityError(
                f"Expected Yb_true shape [T, {len(var_codes)}, H, W], got {a.shape}."
            )
        if not np.isfinite(a).all():
            raise DatasetIntegrityError("Non-finite values in Yb_true while computing base rates.")
        pos += a.sum(axis=(0, 2, 3))
        total += int(a.shape[0] * a.shape[2] * a.shape[3])
    return {var_codes[i]: float(pos[i] / total) for i in range(len(var_codes))}


def compute_focal_alpha_from_train_rates(
    train_base_rates: Mapping[str, float],
    var_codes: tuple[str, ...] = VAR_CODES,
    min_alpha: float = 0.72,
    max_alpha: float = 0.96,
) -> list[float]:
    """Derive per-variable focal alpha strictly from `train_base_rates`."""
    missing = [v for v in var_codes if v not in train_base_rates]
    if missing:
        raise DatasetIntegrityError(f"Missing train base rates for variables: {missing}")
    return [
        float(np.clip(1.0 - float(train_base_rates[v]), min_alpha, max_alpha))
        for v in var_codes
    ]


def assert_splits_independent_and_non_empty(
    split_dates: Mapping[str, Sequence[datetime.date]],
    *,
    required_splits: tuple[str, ...] = REQUIRED_SPLITS,
    min_purge_days: int = T,
) -> None:
    """Assert every required split is non-empty, disjoint, and temporally purged.

    Prevents overlapping 10-day forecast/verification windows across adjacent splits.
    """
    for split_name in required_splits:
        dates = split_dates.get(split_name)
        if not dates:
            raise DatasetIntegrityError(
                f"Required split '{split_name}' is empty. Silent split substitution is forbidden."
            )

    seen_dates: dict[datetime.date, str] = {}
    for split_name in required_splits:
        for d in split_dates[split_name]:
            if d in seen_dates:
                raise DatasetIntegrityError(
                    f"Duplicate init date {d.isoformat()} appears in both "
                    f"'{seen_dates[d]}' and '{split_name}'."
                )
            seen_dates[d] = split_name

    # Check chronological purge gap between consecutive splits.
    ordered = sorted(
        [(min(split_dates[s]), max(split_dates[s]), s) for s in required_splits],
        key=lambda item: item[0],
    )
    for idx in range(len(ordered) - 1):
        _, max_prev, name_prev = ordered[idx]
        min_next, _, name_next = ordered[idx + 1]
        gap_days = (min_next - max_prev).days
        if gap_days <= min_purge_days:
            raise DatasetIntegrityError(
                f"Temporal purge gap violation between '{name_prev}' (max {max_prev.isoformat()}) "
                f"and '{name_next}' (min {min_next.isoformat()}): gap={gap_days}d <= required {min_purge_days}d."
            )


def validate_cycle_cache(
    cycle_dir: Path,
    *,
    expected_preprocessing_version: str = PREPROCESSING_VERSION,
    expected_feature_schema_version: str = FEATURE_SCHEMA_VERSION,
    expected_target_schema_version: str = TARGET_SCHEMA_VERSION,
    verify_hashes: bool = True,
) -> dict:
    """Validate a staged cycle directory's manifest, schema versions, shapes, dtypes, finiteness, and SHA-256."""
    manifest_path = cycle_dir / "cycle_manifest.json"
    if not manifest_path.is_file():
        raise DatasetIntegrityError(f"Missing cycle_manifest.json in {cycle_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("preprocessing_version") != expected_preprocessing_version:
        raise DatasetIntegrityError(
            f"Stale preprocessing_version in {cycle_dir.name}: "
            f"{manifest.get('preprocessing_version')} != {expected_preprocessing_version}"
        )
    if manifest.get("feature_schema_version") != expected_feature_schema_version:
        raise DatasetIntegrityError(
            f"Stale feature_schema_version in {cycle_dir.name}: "
            f"{manifest.get('feature_schema_version')} != {expected_feature_schema_version}"
        )
    if manifest.get("target_schema_version") != expected_target_schema_version:
        raise DatasetIntegrityError(
            f"Stale target_schema_version in {cycle_dir.name}: "
            f"{manifest.get('target_schema_version')} != {expected_target_schema_version}"
        )

    files_meta = manifest.get("files", {})
    for fname, exp_shape in EXPECTED_CYCLE_SHAPES.items():
        fpath = cycle_dir / fname
        if not fpath.is_file():
            raise DatasetIntegrityError(f"Missing required cached file {fname} in {cycle_dir}")
        arr = np.load(fpath)
        if arr.dtype != np.float32:
            raise DatasetIntegrityError(f"{fname} dtype {arr.dtype} != float32 in {cycle_dir}")
        if tuple(arr.shape) != exp_shape:
            raise DatasetIntegrityError(
                f"{fname} shape {tuple(arr.shape)} != expected {exp_shape} in {cycle_dir}"
            )
        if not np.isfinite(arr).all():
            raise DatasetIntegrityError(f"{fname} contains non-finite values in {cycle_dir}")
        if verify_hashes:
            recorded_hash = files_meta.get(fname, {}).get("sha256")
            if not recorded_hash:
                raise DatasetIntegrityError(f"Missing recorded SHA-256 for {fname} in {cycle_dir}")
            actual_hash = compute_file_sha256(fpath)
            if actual_hash != recorded_hash:
                raise DatasetIntegrityError(
                    f"SHA-256 mismatch for {fname} in {cycle_dir}: {actual_hash} != {recorded_hash}"
                )

    gefs_path = cycle_dir / "gefs_spread.npy"
    if gefs_path.is_file():
        g_arr = np.load(gefs_path)
        if g_arr.dtype != np.float32 or tuple(g_arr.shape) != (T, V, H, W):
            raise DatasetIntegrityError(
                f"gefs_spread.npy invalid shape/dtype {g_arr.shape} {g_arr.dtype} in {cycle_dir}"
            )
        if verify_hashes and "gefs_spread.npy" in files_meta:
            if compute_file_sha256(gefs_path) != files_meta["gefs_spread.npy"]["sha256"]:
                raise DatasetIntegrityError(f"SHA-256 mismatch for gefs_spread.npy in {cycle_dir}")

    return manifest


def atomic_write_cycle(
    target_dir: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, object],
) -> dict:
    """Write cycle tensors + `cycle_manifest.json` to a temp dir, validate, and atomically promote."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=f".tmp_{target_dir.name}_", dir=str(target_dir.parent)))
    try:
        files_meta: dict[str, dict[str, object]] = {}
        for fname, arr in arrays.items():
            a32 = np.asarray(arr, dtype=np.float32)
            fpath = tmp_root / fname
            np.save(fpath, a32)
            files_meta[fname] = {
                "shape": list(a32.shape),
                "dtype": str(a32.dtype),
                "sha256": compute_file_sha256(fpath),
                "finite_fraction": float(np.isfinite(a32).mean()) if a32.size else 0.0,
            }

        manifest = {
            **dict(metadata),
            "preprocessing_version": PREPROCESSING_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "target_schema_version": TARGET_SCHEMA_VERSION,
            "files": files_meta,
            "validation_status": "VALIDATED",
        }
        (tmp_root / "cycle_manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        validate_cycle_cache(tmp_root, verify_hashes=True)

        if target_dir.exists():
            backup = target_dir.with_name(f".old_{target_dir.name}")
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(target_dir, backup)
            try:
                os.replace(tmp_root, target_dir)
            except Exception:
                os.replace(backup, target_dir)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(tmp_root, target_dir)
        return manifest
    except Exception:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise
