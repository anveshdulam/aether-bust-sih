"""Deterministic unit tests for Phase 1 GFS/GEFS/ERA5 data integrity contracts."""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from app.constants import H, W, lat_vector, lon_vector
from app.data.era5_reader import (
    ERA5ValidationError,
    aggregate_era5_24h_precip,
    validate_era5_hourly_window,
)
from app.data.gefs_reader import gefs_spread_patterns_for_lead, summarize_gefs_availability
from app.data.grib_metadata import (
    GribFieldRecord,
    GribValidationError,
    parse_step_range_hours,
    step_range_matches_hours,
)
from app.data.grib_reader import read_grib_records, select_required_field
from app.data.grid import GridValidationError, regrid_to_india_south_up
from app.data.precipitation import (
    PrecipitationValidationError,
    deaccumulate_daily_precip,
    validate_gfs_cumulative_step_ranges,
)
from app.data.units import (
    UnitValidationError,
    convert_geopotential_to_gpm,
    convert_precip_to_mm,
    convert_pressure_to_hpa,
    convert_temperature_to_k,
)


def test_step_range_parsing_and_cumulative_validation():
    assert parse_step_range_hours("0-24") == (0, 24)
    assert parse_step_range_hours("42-48") == (42, 48)
    assert parse_step_range_hours("24") == (24, 24)
    assert step_range_matches_hours("0-120", 0, 120) is True
    assert step_range_matches_hours("114-120", 0, 120) is False

    validate_gfs_cumulative_step_ranges([f"0-{d * 24}" for d in range(1, 11)])

    with pytest.raises(GribValidationError):
        validate_gfs_cumulative_step_ranges(["0-24", "18-48"])
    with pytest.raises(GribValidationError):
        parse_step_range_hours("48-24")


def test_deaccumulate_daily_precip_equivalence_and_guards():
    rng = np.random.default_rng(42)
    daily_true = rng.uniform(0.0, 25.0, size=(10, 8, 8)).astype(np.float32)
    cum = np.cumsum(daily_true, axis=0)

    # Exact equivalence on clean monotonic cumulative sequence
    out = deaccumulate_daily_precip(cum)
    np.testing.assert_allclose(out, daily_true, atol=1e-4)

    # Tiny rounding noise (-0.05 mm) clamped safely to 0 on Day 0 and later days
    cum_noisy = cum.copy()
    cum_noisy[0, 0, 0] = -0.05
    cum_noisy[2, 0, 0] = cum_noisy[1, 0, 0] - 0.05
    noisy_out = deaccumulate_daily_precip(cum_noisy)
    assert noisy_out[0, 0, 0] == 0.0
    assert noisy_out[2, 0, 0] == 0.0

    # Intermediate negative Day 0 value between -max_reset_mm and -tol_mm rejected consistently
    cum_day0_bad = cum.copy()
    cum_day0_bad[0, 1, 2] = -0.5
    with pytest.raises(PrecipitationValidationError, match="tolerance"):
        deaccumulate_daily_precip(cum_day0_bad)

    # Large negative reset rejected loudly
    cum_reset = cum.copy()
    cum_reset[3, 2, 4] = cum_reset[2, 2, 4] - 12.5
    with pytest.raises(PrecipitationValidationError, match="reset/corruption"):
        deaccumulate_daily_precip(cum_reset)

    # NaN rejected
    cum_nan = cum.copy()
    cum_nan[4, 1, 1] = np.nan
    with pytest.raises(PrecipitationValidationError, match="Non-finite"):
        deaccumulate_daily_precip(cum_nan)


def test_explicit_unit_conversions_and_missing_unit_rejection():
    np.testing.assert_allclose(convert_pressure_to_hpa(np.array([101325.0]), "Pa"), [1013.25])
    np.testing.assert_allclose(convert_pressure_to_hpa(np.array([1013.25]), "hPa"), [1013.25])
    np.testing.assert_allclose(convert_precip_to_mm(np.array([0.025]), "m"), [25.0])
    np.testing.assert_allclose(convert_precip_to_mm(np.array([25.0]), "kg m**-2"), [25.0])
    np.testing.assert_allclose(convert_geopotential_to_gpm(np.array([58839.9]), "m**2 s**-2"), [6000.0], atol=0.1)
    np.testing.assert_allclose(convert_temperature_to_k(np.array([25.0]), "C"), [298.15], atol=0.01)

    with pytest.raises(UnitValidationError):
        convert_pressure_to_hpa(np.array([101325.0]), "")
    with pytest.raises(UnitValidationError):
        convert_precip_to_mm(np.array([10.0]), "inches")


def test_grid_regrid_orientation_wrap_and_extrapolation_guard():
    lats = np.linspace(38.0, 5.5, 34)  # north-down
    lons = np.linspace(67.5, 100.5, 34)
    yy, xx = np.meshgrid(lats, lons, indexing="ij")
    field = (yy + xx).astype(np.float32)

    out = regrid_to_india_south_up(field, lats, lons)
    assert out.shape == (H, W)
    # Row 0 is south (6.0N), row -1 is north (37.75N)
    assert out[0, 0] == pytest.approx(float(lat_vector()[0] + lon_vector()[0]), abs=0.05)
    assert out[-1, -1] == pytest.approx(float(lat_vector()[-1] + lon_vector()[-1]), abs=0.05)

    # Insufficient domain coverage must fail instead of extrapolating
    with pytest.raises(GridValidationError):
        regrid_to_india_south_up(field[:10, :10], lats[:10], lons[:10])

    # Non-monotonic latitudes must fail
    bad_lats = lats.copy()
    bad_lats[3], bad_lats[4] = bad_lats[4], bad_lats[3]
    with pytest.raises(GridValidationError):
        regrid_to_india_south_up(field, bad_lats, lons)


def test_gefs_patterns_explicit_6h_and_availability_mask():
    pats = dict((tag, pat) for pat, tag in gefs_spread_patterns_for_lead(2))
    assert "tp_6h_spread" in pats
    assert "42-48 hour acc fcst:ens std dev" in pats["tp_6h_spread"]

    cube = np.full((10, 4, 8, 8), np.nan, dtype=np.float32)
    cube[:, 0] = 1.5
    cube[:5, 1] = 0.8
    avail = summarize_gefs_availability(cube)
    assert avail["t2m"] == 1.0
    assert avail["tp"] == 0.5
    assert avail["z500"] == 0.0
    assert avail["ws850"] == 0.0


def test_era5_hourly_window_completeness_and_nan_rejection():
    end_dt = datetime.datetime(2023, 5, 13, 12, 0, tzinfo=datetime.timezone.utc)
    ts = [end_dt - datetime.timedelta(hours=23 - i) for i in range(24)]
    validate_era5_hourly_window(ts, end_dt)

    # 1 mm/hr == 0.001 m/hr => 24 mm total
    hourly = np.full((24, 4, 4), 0.001, dtype=np.float32)
    total_mm = aggregate_era5_24h_precip(hourly, units="m", timestamps=ts, expected_end_utc=end_dt)
    np.testing.assert_allclose(total_mm, 24.0, atol=1e-4)

    # Missing hour rejected
    with pytest.raises(ERA5ValidationError):
        validate_era5_hourly_window(ts[:-1], end_dt)

    # NaN rejected (no silent nansum)
    hourly_nan = hourly.copy()
    hourly_nan[5, 0, 0] = np.nan
    with pytest.raises(ERA5ValidationError, match="Non-finite"):
        aggregate_era5_24h_precip(hourly_nan, units="m", timestamps=ts, expected_end_utc=end_dt)


def test_grib_reader_rejects_mismatched_apcp_and_conflicting_duplicates(tmp_path):
    class _FakeDA:
        def __init__(self, vals, attrs):
            self.values = vals
            self.attrs = attrs
            self.dims = ("latitude", "longitude")
            self.coords = {}

    class _FakeDS:
        def __init__(self, data_vars):
            self.data_vars = data_vars
            self.coords = {
                "latitude": SimpleNamespace(values=np.array([6.0, 38.0])),
                "longitude": SimpleNamespace(values=np.array([68.0, 100.0])),
            }

        def __getitem__(self, k):
            return self.data_vars[k] if k in self.data_vars else self.coords[k]

        def close(self):
            pass

    fake_tp_bad = _FakeDA(
        np.ones((2, 2), dtype=np.float32),
        {"GRIB_shortName": "tp", "GRIB_typeOfLevel": "surface", "GRIB_stepRange": "42-48", "units": "kg m**-2"},
    )
    with patch("cfgrib.open_datasets", return_value=[_FakeDS({"tp": fake_tp_bad})]):
        with pytest.raises(GribValidationError, match="APCP stepRange mismatch"):
            read_grib_records(tmp_path / "dummy.grib2", expected_apcp_range=(0, 48))

    dup1 = _FakeDA(
        np.ones((2, 2), dtype=np.float32),
        {"GRIB_shortName": "t2m", "GRIB_typeOfLevel": "heightAboveGround", "GRIB_stepRange": "24", "units": "K"},
    )
    dup2 = _FakeDA(
        np.full((2, 2), 2.0, dtype=np.float32),
        {"GRIB_shortName": "t2m", "GRIB_typeOfLevel": "heightAboveGround", "GRIB_stepRange": "24", "units": "K"},
    )
    with patch("cfgrib.open_datasets", return_value=[_FakeDS({"t2m": dup1}), _FakeDS({"t2m": dup2})]):
        with pytest.raises(GribValidationError, match="Conflicting duplicate"):
            read_grib_records(tmp_path / "dummy.grib2")

    with pytest.raises(GribValidationError, match="Missing required"):
        select_required_field({}, ("tp",), context="test_ctx")
