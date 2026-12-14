"""Tests for live NOAA S3 GFS cycle sync service and /forecast-runs/sync-latest endpoint."""

from __future__ import annotations

import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from app.constants import C, H, T, W


@pytest.mark.asyncio
async def test_sync_latest_endpoint_syncs_and_returns_already_current(client, run_service, wired_db, tmp_path):
    """POST /api/v1/forecast-runs/sync-latest should stream/register on first call, then fast-return."""
    fake_run_id = "gfs_20990101_00z"
    fake_init = datetime.datetime(2099, 1, 1, 0, 0, tzinfo=datetime.timezone.utc)
    fake_cube = np.zeros((1, T, C, H, W), dtype=np.float32)

    orig_root = run_service.runner.artifacts_root
    run_service.runner.artifacts_root = tmp_path
    try:
        with (
            patch("app.services.gfs_ingest_service.resolve_latest_s3_cycle", return_value=(fake_run_id, fake_init)),
            patch("app.services.gfs_ingest_service.fetch_gfs_cycle", return_value=fake_cube) as mock_fetch,
        ):
            r1 = await client.post("/api/v1/forecast-runs/sync-latest")
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["run_id"] == fake_run_id
            assert d1["status"] == "synced"
            assert 0.0 <= d1["mean_confidence"] <= 100.0
            assert mock_fetch.call_count == 1
            assert Path(tmp_path, fake_run_id, "X.npy").is_file()
            assert Path(tmp_path, fake_run_id, "bust.npy").is_file()

            r2 = await client.post("/api/v1/forecast-runs/sync-latest")
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["run_id"] == fake_run_id
            assert d2["status"] == "already_current"
            assert mock_fetch.call_count == 1
    finally:
        run_service.runner.artifacts_root = orig_root
        run_service._results.clear()
        run_service._detections.clear()
        if wired_db is not None:
            await wired_db["forecast_runs"].delete_many({"run_id": fake_run_id})
            await wired_db["bust_detections"].delete_many({"run_id": fake_run_id})
            await wired_db["system_telemetry"].delete_many({"run_id": fake_run_id})


@pytest.mark.asyncio
async def test_sync_latest_endpoint_returns_503_when_no_cycle_reachable(client):
    with patch("app.services.gfs_ingest_service.resolve_latest_s3_cycle", return_value=None):
        r = await client.post("/api/v1/forecast-runs/sync-latest")
        assert r.status_code == 503
