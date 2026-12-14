"""Stream real 10-day GFSv16 forecast cycles from NOAA AWS S3 (.idx byte-range)
into backend/artifacts/, run calibrated BustNet inference, and register them in MongoDB.

Usage:
    python scripts/ingest_real_runs.py [--recompute] [--latest]
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from motor.motor_asyncio import AsyncIOMotorClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.indexes import ensure_schema  # noqa: E402
from app.services.gfs_ingest_service import (  # noqa: E402
    fetch_gfs_cycle,
    resolve_latest_s3_cycle,
    sync_cycle,
)
from app.services.run_service import RunService  # noqa: E402

DEFAULT_CYCLES = [
    ("gfs_20261209_12z", datetime.datetime(2026, 12, 9, 12, 0, tzinfo=datetime.timezone.utc)),
    ("gfs_biparjoy_20230613_12z", datetime.datetime(2023, 6, 13, 12, 0, tzinfo=datetime.timezone.utc)),
    ("gfs_mocha_20230512_12z", datetime.datetime(2023, 5, 12, 12, 0, tzinfo=datetime.timezone.utc)),
]

# Backward-compatible export for any caller inspecting old helper name.
_resolve_latest_s3_cycle = resolve_latest_s3_cycle


async def ingest_all(recompute: bool = False, include_latest: bool = False) -> int:
    settings = get_settings()
    client = AsyncIOMotorClient(settings.MONGO_URI, serverSelectionTimeoutMS=10000, uuidRepresentation="standard")
    await client.admin.command("ping")
    db = client[settings.MONGO_DB]
    await ensure_schema(db)

    svc = RunService(settings, db=db)
    svc.load_model()

    cycles = list(DEFAULT_CYCLES)
    if include_latest:
        latest = resolve_latest_s3_cycle()
        if latest and all(rid != latest[0] for rid, _ in cycles):
            cycles.insert(0, latest)

    try:
        for run_id, init_dt in cycles:
            res = await sync_cycle(svc, db, settings, run_id, init_dt, recompute=recompute)
            print(
                f"  -> {run_id}: status={res['status']}, mean_conf={res['mean_confidence']:.2f}%, "
                f"detections={res['detections']}"
            )
    finally:
        client.close()

    print("REAL_GFS_INGEST_OK")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest NOAA S3 GFS cycles into AETHER-BUST.")
    parser.add_argument("--recompute", action="store_true", help="Re-run BustNet inference on cached X.npy cycles.")
    parser.add_argument("--latest", action="store_true", help="Also probe and ingest the latest NOAA S3 GFS cycle.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(ingest_all(recompute=args.recompute, include_latest=args.latest)))
