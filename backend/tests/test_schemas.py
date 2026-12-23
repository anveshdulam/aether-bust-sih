"""Deterministic contract tests for Phase 3 feature and target schemas."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from app.ml.schema import (
    SchemaContractError,
    assert_schema_matches_constants,
    compute_signed_and_abs_error,
    load_feature_schema,
    load_target_schema,
)


def test_canonical_schemas_match_constants_and_norm_stats():
    assert_schema_matches_constants()
    fs = load_feature_schema()
    ch8 = next(ch for ch in fs["channels"] if ch["index"] == 8)
    assert ch8["code"] == "z500_anom"
    assert ch8["semantic_name"] == "z500_offset_5820"
    assert "NOT seasonal climatological anomaly" in ch8["grib_source"]


def test_reordered_feature_or_target_channels_fail_loudly():
    fs = copy.deepcopy(load_feature_schema())
    fs["channels"][3]["index"], fs["channels"][4]["index"] = 4, 3
    fs["channels"] = sorted(fs["channels"], key=lambda ch: ch["index"])
    with pytest.raises(SchemaContractError, match="Feature channel order"):
        assert_schema_matches_constants(feature_schema=fs)

    ts = copy.deepcopy(load_target_schema())
    ts["targets"][0]["forecast_input_channel_index"] = 5
    with pytest.raises(SchemaContractError, match="points to input channel"):
        assert_schema_matches_constants(target_schema=ts)


def test_signed_and_absolute_error_separation():
    forecast = np.array([300.0, 295.0, 298.0], dtype=np.float32)
    verification = np.array([297.0, 299.0, 298.0], dtype=np.float32)
    signed, absolute = compute_signed_and_abs_error(forecast, verification)
    np.testing.assert_allclose(signed, [3.0, -4.0, 0.0])
    np.testing.assert_allclose(absolute, [3.0, 4.0, 0.0])

    with pytest.raises(SchemaContractError, match="Non-finite"):
        compute_signed_and_abs_error(np.array([np.nan]), np.array([1.0]))
