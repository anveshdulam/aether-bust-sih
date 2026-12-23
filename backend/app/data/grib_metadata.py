"""GRIB message metadata model and step-range parsing helpers."""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import re

import numpy as np


class GribValidationError(ValueError):
    """Raised when GRIB metadata is missing, ambiguous, duplicated, or mismatched."""


@dataclass(frozen=True)
class GribFieldRecord:
    """Extracted 2D meteorological field paired with explicit source metadata."""

    key: str
    values: np.ndarray
    lats: np.ndarray
    lons: np.ndarray
    short_name: str
    level: int | None
    type_of_level: str
    step_type: str
    step_range: str
    units: str
    init_time: datetime.datetime | None
    valid_time: datetime.datetime | None
    source_key: str

    @property
    def grid_shape(self) -> tuple[int, int]:
        return tuple(int(x) for x in self.values.shape)  # type: ignore[return-value]


_STEP_RANGE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")
_SINGLE_STEP_RE = re.compile(r"^\s*(\d+)\s*$")


def parse_step_range_hours(step_range: str | int | float) -> tuple[int, int]:
    """Parse GRIB `stepRange` into `(start_hour, end_hour)` integers.

    Rejects malformed strings instead of guessing.
    """
    text = str(step_range).strip()
    m = _STEP_RANGE_RE.match(text)
    if m:
        s_hr, e_hr = int(m.group(1)), int(m.group(2))
        if e_hr < s_hr:
            raise GribValidationError(f"Invalid descending GRIB stepRange '{text}'")
        return s_hr, e_hr
    m_single = _SINGLE_STEP_RE.match(text)
    if m_single:
        hr = int(m_single.group(1))
        return hr, hr
    raise GribValidationError(f"Unparseable GRIB stepRange '{text}'")


def step_range_matches_hours(
    step_range: str | int | float,
    expected_start_hour: int,
    expected_end_hour: int,
) -> bool:
    """Return True iff `step_range` parses exactly to `(expected_start_hour, expected_end_hour)`."""
    s_hr, e_hr = parse_step_range_hours(step_range)
    return s_hr == expected_start_hour and e_hr == expected_end_hour
