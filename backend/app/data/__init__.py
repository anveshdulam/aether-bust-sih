"""Shared meteorological data validation and preprocessing contracts (Phase 1)."""

from app.data.dataset_integrity import (
    EXPECTED_CYCLE_SHAPES,
    FEATURE_SCHEMA_VERSION,
    PREPROCESSING_VERSION,
    REQUIRED_SPLITS,
    TARGET_SCHEMA_VERSION,
    DatasetIntegrityError,
    assert_splits_independent_and_non_empty,
    atomic_write_cycle,
    compute_file_sha256,
    compute_focal_alpha_from_train_rates,
    compute_split_base_rates,
    validate_cycle_cache,
)
from app.data.era5_reader import (
    ERA5ValidationError,
    aggregate_era5_24h_precip,
    validate_era5_hourly_window,
)
from app.data.gefs_reader import (
    gefs_spread_patterns_for_lead,
    summarize_gefs_availability,
)
from app.data.grib_metadata import (
    GribFieldRecord,
    GribValidationError,
    parse_step_range_hours,
    step_range_matches_hours,
)
from app.data.grib_reader import (
    gfs_patterns_for_lead,
    read_grib_records,
    select_required_field,
)
from app.data.grid import (
    GridValidationError,
    regrid_to_india_south_up,
)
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

__all__ = [
    "ERA5ValidationError",
    "GridValidationError",
    "GribFieldRecord",
    "GribValidationError",
    "PrecipitationValidationError",
    "UnitValidationError",
    "aggregate_era5_24h_precip",
    "convert_geopotential_to_gpm",
    "convert_precip_to_mm",
    "convert_pressure_to_hpa",
    "convert_temperature_to_k",
    "deaccumulate_daily_precip",
    "gefs_spread_patterns_for_lead",
    "gfs_patterns_for_lead",
    "parse_step_range_hours",
    "read_grib_records",
    "regrid_to_india_south_up",
    "select_required_field",
    "step_range_matches_hours",
    "summarize_gefs_availability",
    "validate_era5_hourly_window",
    "validate_gfs_cumulative_step_ranges",
]
