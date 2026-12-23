"""Deterministic unit tests for Phase 2 split leakage, cache validation, and 12Z cycle policy."""

from __future__ import annotations

import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.constants import C, H, T, V, VAR_CODES, W
from app.data.dataset_integrity import (
    PREPROCESSING_VERSION,
    DatasetIntegrityError,
    assert_splits_independent_and_non_empty,
    atomic_write_cycle,
    compute_focal_alpha_from_train_rates,
    compute_split_base_rates,
    validate_cycle_cache,
)
from app.services.gfs_ingest_service import resolve_latest_s3_cycle


def _sample_cycle_arrays(val: float = 1.0):
    return {
        "X.npy": np.full((T, C, H, W), val, dtype=np.float32),
        "Yb_true.npy": np.zeros((T, V, H, W), dtype=np.float32),
        "Ye_true.npy": np.full((T, V, H, W), val, dtype=np.float32),
        "Y_truth.npy": np.full((T, V, H, W), val, dtype=np.float32),
    }


def test_changing_test_labels_leaves_train_stats_and_class_weights_identical():
    rng = np.random.default_rng(7)
    train_yb = [rng.integers(0, 2, size=(T, V, 8, 8)).astype(np.float32)]
    test_yb_a = [np.zeros((T, V, 8, 8), dtype=np.float32)]
    test_yb_b = [np.ones((T, V, 8, 8), dtype=np.float32)]

    train_rates_a = compute_split_base_rates(train_yb)
    alpha_a = compute_focal_alpha_from_train_rates(train_rates_a)
    test_rates_a = compute_split_base_rates(test_yb_a)

    # Flip 100% of test labels; train rates and focal alpha must not move a single bit.
    train_rates_b = compute_split_base_rates(train_yb)
    alpha_b = compute_focal_alpha_from_train_rates(train_rates_b)
    test_rates_b = compute_split_base_rates(test_yb_b)

    assert train_rates_a == train_rates_b
    assert alpha_a == alpha_b
    assert all(r == 0.0 for r in test_rates_a.values())
    assert all(r == 1.0 for r in test_rates_b.values())
    assert set(train_rates_a.keys()) == set(VAR_CODES)


def test_empty_split_and_purge_gap_violations_fail_loudly():
    valid = {
        "train": [datetime.date(2022, 1, 1), datetime.date(2022, 1, 2)],
        "val": [datetime.date(2022, 2, 1)],
        "calibration": [datetime.date(2022, 3, 1)],
        "test": [datetime.date(2022, 4, 1)],
    }
    assert_splits_independent_and_non_empty(valid)

    # Missing calibration split must fail
    missing_cal = {**valid, "calibration": []}
    with pytest.raises(DatasetIntegrityError, match="calibration"):
        assert_splits_independent_and_non_empty(missing_cal)

    # Duplicate date across splits must fail
    dup = {**valid, "val": [datetime.date(2022, 1, 2)]}
    with pytest.raises(DatasetIntegrityError, match="Duplicate"):
        assert_splits_independent_and_non_empty(dup)

    # Insufficient temporal purge gap (<= 10 days) must fail
    tight = {**valid, "val": [datetime.date(2022, 1, 10)]}
    with pytest.raises(DatasetIntegrityError, match="purge gap"):
        assert_splits_independent_and_non_empty(tight)


def test_atomic_write_and_cache_validation_detects_stale_or_corrupt_data(tmp_path):
    cdir = tmp_path / "real_20220512"
    manifest = atomic_write_cycle(
        cdir,
        _sample_cycle_arrays(2.0),
        {"cycle_id": "real_20220512", "split": "train", "source": "NOAA_GFS_12Z_ARCO_ERA5"},
    )
    assert manifest["validation_status"] == "VALIDATED"
    assert validate_cycle_cache(cdir)["preprocessing_version"] == PREPROCESSING_VERSION

    # Bumping expected preprocessing version must invalidate cached cycle
    with pytest.raises(DatasetIntegrityError, match="Stale preprocessing_version"):
        validate_cycle_cache(cdir, expected_preprocessing_version="v99.0")

    # Tampering with X.npy must fail SHA-256 verification
    x_tampered = np.load(cdir / "X.npy")
    x_tampered[0, 0, 0, 0] = 999.0
    np.save(cdir / "X.npy", x_tampered)
    with pytest.raises(DatasetIntegrityError, match="SHA-256 mismatch"):
        validate_cycle_cache(cdir)

    # NaN corruption must fail even with verify_hashes=False
    x_tampered[0, 0, 0, 0] = np.nan
    np.save(cdir / "X.npy", x_tampered)
    with pytest.raises(DatasetIntegrityError, match="non-finite"):
        validate_cycle_cache(cdir, verify_hashes=False)


def test_resolve_latest_s3_cycle_enforces_12z_policy():
    seen_urls: list[str] = []

    def _fake_head(url, timeout=10):
        seen_urls.append(url)
        resp = MagicMock()
        resp.status_code = 200
        return resp

    with patch("app.services.gfs_ingest_service.requests.head", side_effect=_fake_head):
        rid, dt = resolve_latest_s3_cycle(cycle_hour=12)
        assert rid.endswith("_12z")
        assert dt.hour == 12
        assert seen_urls and all("/12/atmos/gfs.t12z." in u for u in seen_urls)
