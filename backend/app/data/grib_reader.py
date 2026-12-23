"""Metadata-retaining GRIB2 extraction with strict duplicate and field checks."""

from __future__ import annotations

import datetime
from pathlib import Path
import threading

import numpy as np

from app.data.grib_metadata import GribFieldRecord, GribValidationError, step_range_matches_hours

_GRIB_LOCK = threading.Lock()


def gfs_patterns_for_lead(lead_day: int) -> list[tuple[str, str]]:
    """Exact NOAA GFS .idx patterns for a single 24h lead day (`1..10`)."""
    return [
        (":TMP:2 m above ground:", "t2m"),
        (f":APCP:surface:0-{lead_day} day acc fcst:", "tp"),
        (f":APCP:surface:0-{lead_day * 24} hour acc fcst:", "tp"),
        (":HGT:500 mb:", "z500"),
        (":UGRD:850 mb:", "u850"),
        (":VGRD:850 mb:", "v850"),
        (":CAPE:surface:", "cape"),
        (":PRMSL:mean sea level:", "mslp"),
        (":UGRD:250 mb:", "u250"),
        (":VGRD:250 mb:", "v250"),
    ]


def _parse_grib_datetime(val) -> datetime.datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime.datetime):
        return val if val.tzinfo else val.replace(tzinfo=datetime.timezone.utc)
    try:
        arr = np.datetime64(val)
        if np.isnat(arr):
            return None
        ts = arr.astype("datetime64[s]").item()
        return ts.replace(tzinfo=datetime.timezone.utc)
    except Exception:
        return None


def _canonical_key(short_name: str, level_type: str, level_val: int | None) -> str:
    cf = short_name.lower()
    if cf in ("u", "v") and level_val is not None:
        return f"{cf}{level_val}"
    if cf in ("gh", "z") and level_val is not None:
        return f"gh{level_val}"
    if cf in ("tp", "apcp") and level_type == "surface":
        return "tp"
    if cf in ("2t", "t2m"):
        return "2t"
    if cf in ("prmsl", "msl"):
        return "prmsl"
    return cf


def _insert_record(
    records: dict[str, GribFieldRecord],
    rec: GribFieldRecord,
) -> None:
    existing = records.get(rec.key)
    if existing is not None:
        same_meta = (
            existing.step_range == rec.step_range
            and existing.units == rec.units
            and existing.grid_shape == rec.grid_shape
        )
        same_vals = same_meta and np.allclose(existing.values, rec.values, equal_nan=True)
        if not same_vals:
            raise GribValidationError(
                f"Conflicting duplicate GRIB field '{rec.key}' "
                f"(existing step={existing.step_range} units={existing.units}, "
                f"new step={rec.step_range} units={rec.units})."
            )
        return
    records[rec.key] = rec


def _read_raw_apcp_step_ranges(grib_path: Path) -> list[str]:
    """Read authoritative GRIB2 `stepRange` values for APCP/tp via eccodes."""
    if not grib_path.is_file():
        return []
    try:
        import eccodes
    except Exception:
        return []
    ranges: list[str] = []
    with open(grib_path, "rb") as fh:
        while True:
            gid = eccodes.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                short_name = str(eccodes.codes_get(gid, "shortName")).lower()
                if short_name in ("tp", "apcp"):
                    s_range = str(eccodes.codes_get(gid, "stepRange"))
                    ranges.append(s_range)
            finally:
                eccodes.codes_release(gid)
    return ranges


def read_grib_records(
    grib_path: Path,
    *,
    source_key: str = "",
    expected_apcp_range: tuple[int, int] | None = None,
) -> dict[str, GribFieldRecord]:
    """Read GRIB2 messages preserving full metadata and rejecting conflicting duplicates."""
    import cfgrib

    raw_apcp_ranges = (
        _read_raw_apcp_step_ranges(grib_path) if expected_apcp_range is not None else []
    )
    if expected_apcp_range is not None and raw_apcp_ranges:
        exp_s, exp_e = expected_apcp_range
        for raw_r in raw_apcp_ranges:
            if not step_range_matches_hours(raw_r, exp_s, exp_e):
                raise GribValidationError(
                    f"APCP binary GRIB2 stepRange mismatch in {source_key or grib_path.name}: "
                    f"expected '{exp_s}-{exp_e}', got '{raw_r}'."
                )

    records: dict[str, GribFieldRecord] = {}
    with _GRIB_LOCK:
        datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
        try:
            for ds in datasets:
                lat_c = "latitude" if "latitude" in ds.coords else "lat"
                lon_c = "longitude" if "longitude" in ds.coords else "lon"
                lats = np.asarray(ds[lat_c].values, dtype=np.float64)
                lons = np.asarray(ds[lon_c].values, dtype=np.float64)
                init_dt = _parse_grib_datetime(ds.coords["time"].values) if "time" in ds.coords else None
                valid_dt = (
                    _parse_grib_datetime(ds.coords["valid_time"].values)
                    if "valid_time" in ds.coords
                    else None
                )
                for vname in ds.data_vars:
                    da = ds[vname]
                    cf = str(da.attrs.get("GRIB_shortName", vname))
                    level_type = str(da.attrs.get("GRIB_typeOfLevel", ""))
                    step_type = str(da.attrs.get("GRIB_stepType", ""))
                    step_range = str(da.attrs.get("GRIB_stepRange", ""))
                    units = str(da.attrs.get("units", da.attrs.get("GRIB_units", "")))

                    if "isobaricInhPa" in da.dims:
                        for lvl in np.atleast_1d(da.coords["isobaricInhPa"].values):
                            lvl_int = int(lvl)
                            arr2d = np.squeeze(np.asarray(da.sel(isobaricInhPa=lvl).values, dtype=np.float32))
                            if arr2d.ndim != 2:
                                continue
                            key = _canonical_key(cf, level_type, lvl_int)
                            _insert_record(
                                records,
                                GribFieldRecord(
                                    key=key,
                                    values=arr2d,
                                    lats=lats,
                                    lons=lons,
                                    short_name=cf,
                                    level=lvl_int,
                                    type_of_level=level_type,
                                    step_type=step_type,
                                    step_range=step_range,
                                    units=units,
                                    init_time=init_dt,
                                    valid_time=valid_dt,
                                    source_key=source_key or str(grib_path.name),
                                ),
                            )
                        continue

                    arr = np.squeeze(np.asarray(da.values, dtype=np.float32))
                    if arr.ndim != 2:
                        continue
                    raw_lvl = da.attrs.get("GRIB_level", None)
                    lvl_int = int(raw_lvl) if raw_lvl is not None else None
                    key = _canonical_key(cf, level_type, lvl_int)
                    if key == "tp" and expected_apcp_range is not None:
                        exp_s, exp_e = expected_apcp_range
                        if not step_range and raw_apcp_ranges:
                            step_range = raw_apcp_ranges[0]
                        if not step_range_matches_hours(step_range, exp_s, exp_e):
                            raise GribValidationError(
                                f"APCP stepRange mismatch in {source_key or grib_path.name}: "
                                f"expected '{exp_s}-{exp_e}', got '{step_range}'."
                            )
                        if init_dt is not None and valid_dt is not None:
                            lead_hr = int(round((valid_dt - init_dt).total_seconds() / 3600.0))
                            if lead_hr != exp_e:
                                raise GribValidationError(
                                    f"APCP valid_time lead mismatch in {source_key or grib_path.name}: "
                                    f"expected +{exp_e}h, got +{lead_hr}h."
                                )
                    _insert_record(
                        records,
                        GribFieldRecord(
                            key=key,
                            values=arr,
                            lats=lats,
                            lons=lons,
                            short_name=cf,
                            level=lvl_int,
                            type_of_level=level_type,
                            step_type=step_type,
                            step_range=step_range,
                            units=units,
                            init_time=init_dt,
                            valid_time=valid_dt,
                            source_key=source_key or str(grib_path.name),
                        ),
                    )
        finally:
            for ds in datasets:
                ds.close()
    return records


def select_required_field(
    records: dict[str, GribFieldRecord],
    candidates: tuple[str, ...],
    *,
    context: str,
) -> GribFieldRecord:
    """Return the first matching required field or raise `GribValidationError`."""
    for key in candidates:
        if key in records:
            return records[key]
    raise GribValidationError(
        f"Missing required GRIB field from {candidates} in {context}. "
        f"Available keys: {sorted(records.keys())}"
    )
