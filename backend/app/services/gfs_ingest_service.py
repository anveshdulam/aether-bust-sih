"""Live NOAA AWS S3 GFSv16 .idx streaming and BustNet V2 ingestion service."""

from __future__ import annotations

import asyncio
import datetime
import logging
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from fastapi.concurrency import run_in_threadpool

from app.config import BACKEND_ROOT, Settings
from app.constants import C, H, T, W
from app.data.grib_reader import gfs_patterns_for_lead, read_grib_records, select_required_field
from app.data.grid import regrid_to_india_south_up
from app.data.precipitation import deaccumulate_daily_precip
from app.data.units import (
    convert_geopotential_to_gpm,
    convert_precip_to_mm,
    convert_pressure_to_hpa,
    convert_temperature_to_k,
)
from app.services.run_service import RunService

logger = logging.getLogger("aether_bust.gfs_sync")

_SYNC_LOCK = asyncio.Lock()


def _gfs_patterns_for_lead(lead_day: int) -> list[tuple[str, str]]:
    """Backward-compatible wrapper around shared GFS `.idx` patterns."""
    return gfs_patterns_for_lead(lead_day)


def _fetch_idx_grib_subset(base_url: str, patterns: list[tuple[str, str]], tmp_grib: Path) -> bool:
    r_idx = requests.get(base_url + ".idx", timeout=20)
    if r_idx.status_code != 200:
        return False
    lines = [ln for ln in r_idx.text.strip().splitlines() if ln.strip()]
    entries = []
    for i, line in enumerate(lines):
        parts = line.split(":")
        if len(parts) < 6:
            continue
        start_b = int(parts[1])
        end_b = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else None
        entries.append((start_b, end_b, line))

    ranges, matched = [], set()
    for start_b, end_b, line in entries:
        for pat, tag in patterns:
            if pat in line and tag not in matched:
                ranges.append((start_b, end_b))
                matched.add(tag)
                break

    if not ranges:
        return False

    tmp_grib.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_grib, "wb") as out_f:
        for s_b, e_b in ranges:
            hdr = {"Range": f"bytes={s_b}-{e_b}" if e_b is not None else f"bytes={s_b}-"}
            content = None
            for attempt in range(4):
                try:
                    r_bin = requests.get(base_url, headers=hdr, timeout=45)
                    r_bin.raise_for_status()
                    content = r_bin.content
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(1.5 * (attempt + 1))
            out_f.write(content)
    return True


def fetch_gfs_cycle(init_dt: datetime.datetime, tmp_dir: Path) -> np.ndarray:
    """Download and validate one 10-day GFS 0.25deg cycle as `[1, 10, 10, 128, 128]`.

    Enforces exact cumulative `APCP` `stepRange`, metadata-driven unit conversion,
    grid monotonicity/coverage, strict required fields (no silent zero substitution),
    and validated daily precipitation deaccumulation.
    """
    dstr = init_dt.strftime("%Y%m%d")
    cyc = f"{init_dt.hour:02d}"
    X_phys = np.zeros((T, C, H, W), dtype=np.float32)

    def _one_lead(lead_idx: int):
        lead_day = lead_idx + 1
        fhr = lead_day * 24
        url = (
            f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{dstr}/{cyc}/atmos/"
            f"gfs.t{cyc}z.pgrb2.0p25.f{fhr:03d}"
        )
        grib_f = tmp_dir / f"gfs_{dstr}_{cyc}z_f{fhr:03d}.grib2"
        ctx = f"{dstr}_{cyc}z_f{fhr:03d}"
        try:
            if not _fetch_idx_grib_subset(url, gfs_patterns_for_lead(lead_day), grib_f):
                raise RuntimeError(f"GFS .idx fetch failed: {url}")

            records = read_grib_records(
                grib_f,
                source_key=url,
                expected_apcp_range=(0, fhr),
            )

            t2m_rec = select_required_field(records, ("2t", "t2m"), context=ctx)
            tp_rec = select_required_field(records, ("tp",), context=ctx)
            z500_rec = select_required_field(records, ("gh500", "gh"), context=ctx)
            u850_rec = select_required_field(records, ("u850",), context=ctx)
            v850_rec = select_required_field(records, ("v850",), context=ctx)
            cape_rec = select_required_field(records, ("cape",), context=ctx)
            prmsl_rec = select_required_field(records, ("prmsl", "msl"), context=ctx)
            u250_rec = select_required_field(records, ("u250",), context=ctx)
            v250_rec = select_required_field(records, ("v250",), context=ctx)

            t2m = convert_temperature_to_k(
                regrid_to_india_south_up(t2m_rec.values, t2m_rec.lats, t2m_rec.lons),
                t2m_rec.units,
            )
            tp_cum = convert_precip_to_mm(
                regrid_to_india_south_up(tp_rec.values, tp_rec.lats, tp_rec.lons),
                tp_rec.units,
            )
            z500 = convert_geopotential_to_gpm(
                regrid_to_india_south_up(z500_rec.values, z500_rec.lats, z500_rec.lons),
                z500_rec.units,
            )
            u850 = regrid_to_india_south_up(u850_rec.values, u850_rec.lats, u850_rec.lons)
            v850 = regrid_to_india_south_up(v850_rec.values, v850_rec.lats, v850_rec.lons)
            cape = np.maximum(
                regrid_to_india_south_up(cape_rec.values, cape_rec.lats, cape_rec.lons),
                np.float32(0.0),
            )
            mslp = convert_pressure_to_hpa(
                regrid_to_india_south_up(prmsl_rec.values, prmsl_rec.lats, prmsl_rec.lons),
                prmsl_rec.units,
            )
            u250 = regrid_to_india_south_up(u250_rec.values, u250_rec.lats, u250_rec.lons)
            v250 = regrid_to_india_south_up(v250_rec.values, v250_rec.lats, v250_rec.lons)

            ws850 = np.sqrt(u850**2 + v850**2)
            z500_anom = z500 - np.float32(5820.0)
            shear = np.sqrt((u250 - u850) ** 2 + (v250 - v850) ** 2)
            stack = np.stack([t2m, tp_cum, z500, u850, v850, ws850, cape, mslp, z500_anom, shear], axis=0)
            if not np.isfinite(stack).all():
                raise ValueError(f"Non-finite values in extracted GFS stack for {ctx}")
            return lead_idx, stack.astype(np.float32)
        finally:
            grib_f.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=5) as ex:
        for lead_idx, stack in ex.map(_one_lead, range(T)):
            X_phys[lead_idx] = stack

    X_phys[:, 1] = deaccumulate_daily_precip(X_phys[:, 1])
    return np.expand_dims(X_phys, axis=0)


def resolve_latest_s3_cycle(cycle_hour: int | None = None) -> tuple[str, datetime.datetime] | None:
    """Probe NOAA S3 for the newest complete 10-day GFS cycle.

    When `cycle_hour` is specified (e.g. `12` to stay in-distribution with the
    trained 12Z BustNet model), only that initialization hour is queried.
    """
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    if cycle_hour is not None:
        if cycle_hour not in (0, 6, 12, 18):
            raise ValueError(f"Unsupported GFS cycle hour: {cycle_hour}")
        step_range = range(0, 4)
        for day_back in step_range:
            cand = (now_utc - datetime.timedelta(days=day_back)).replace(
                hour=cycle_hour, minute=0, second=0, microsecond=0
            )
            if cand > now_utc - datetime.timedelta(hours=4):
                continue
            dstr = cand.strftime("%Y%m%d")
            cyc = f"{cand.hour:02d}"
            url_f240 = (
                f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{dstr}/{cyc}/atmos/"
                f"gfs.t{cyc}z.pgrb2.0p25.f{T * 24:03d}.idx"
            )
            try:
                r = requests.head(url_f240, timeout=10)
                if r.status_code == 200:
                    return f"gfs_{dstr}_{cyc}z", cand
            except Exception:
                continue
        return None

    for back_hours in range(4, 72, 6):
        cand = (now_utc - datetime.timedelta(hours=back_hours)).replace(minute=0, second=0, microsecond=0)
        cand = cand.replace(hour=(cand.hour // 6) * 6)
        dstr = cand.strftime("%Y%m%d")
        cyc = f"{cand.hour:02d}"
        url_f240 = (
            f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{dstr}/{cyc}/atmos/"
            f"gfs.t{cyc}z.pgrb2.0p25.f{T * 24:03d}.idx"
        )
        try:
            r = requests.head(url_f240, timeout=10)
            if r.status_code == 200:
                return f"gfs_{dstr}_{cyc}z", cand
        except Exception:
            continue
    return None


async def sync_cycle(
    svc: RunService,
    db,
    settings: Settings,
    run_id: str,
    init_dt: datetime.datetime,
    recompute: bool = False,
) -> dict:
    """Ensure a GFS cycle exists on disk, run BustNet inference, and register in MongoDB."""
    run_dir = svc.runner.run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    x_path = run_dir / "X.npy"
    norm_src = BACKEND_ROOT / "app" / "ml" / "norm_stats.json"

    already_on_disk = x_path.exists() and (run_dir / "bust.npy").exists()
    already_in_db = True
    if db is not None:
        already_in_db = (await db["forecast_runs"].find_one({"run_id": run_id})) is not None

    if already_on_disk and already_in_db and not recompute:
        doc = await run_in_threadpool(svc.run_document, run_id)
        return {
            "run_id": run_id,
            "init_time": init_dt.isoformat(),
            "status": "already_current",
            "mean_confidence": float(doc["mean_confidence"]),
            "detections": None,
        }

    is_new = not x_path.exists()
    if is_new:
        logger.info("Streaming live GFS 10-day cycle %s (%s) from NOAA S3...", run_id, init_dt.isoformat())
        with tempfile.TemporaryDirectory() as td:
            X = await run_in_threadpool(fetch_gfs_cycle, init_dt, Path(td))
            np.save(x_path, X)

    # Persist verifiable NOAA GFS ingestion manifest (Phase 8 provenance contract)
    manifest_path = run_dir / "run_manifest.json"
    if is_new or not manifest_path.exists():
        import json
        from app.ml.artifacts_manifest import compute_sha256

        manifest = {
            "run_id": run_id,
            "source": "NOAA_GFS",
            "init_time": init_dt.isoformat(),
            "cycle_hour": int(init_dt.hour),
            "download_time_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
            "input_sha256": compute_sha256(x_path),
            "preprocessing_version": "v3.0",
            "feature_schema_version": "c10_v1",
            "data_status": "COMPLETE",
            "verified_live_s3": True,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if norm_src.is_file():
        shutil.copyfile(norm_src, run_dir / "norm_stats.json")

    if is_new or recompute or not (run_dir / "bust.npy").exists():
        for stale in ("bust.npy", "error.npy", "confidence.npy"):
            (run_dir / stale).unlink(missing_ok=True)
        svc._results.clear()
        svc._detections.clear()

    res = await run_in_threadpool(svc.get_result, run_id)
    doc = await run_in_threadpool(svc.run_document, run_id)
    doc["init_time"] = init_dt
    doc["source_model"] = "GFS"

    n_det = None
    if db is not None:
        db_doc = dict(doc)
        db_doc.pop("data_manifest_verified", None)
        db_doc.pop("prediction_source", None)
        created_at = db_doc.pop("created_at")
        await db["forecast_runs"].update_one(
            {"run_id": run_id},
            {"$set": db_doc, "$setOnInsert": {"created_at": created_at}},
            upsert=True,
        )
        n_det = await svc.persist_detections(run_id)
        if is_new:
            await db["system_telemetry"].insert_one(
                {
                    "event_id": f"evt-{uuid.uuid4().hex[:12]}",
                    "kind": "INFERENCE",
                    "severity": "INFO",
                    "run_id": run_id,
                    "message": f"Synced live NOAA GFS cycle {run_id} ({n_det} bust detections, mean_conf={doc['mean_confidence']:.1f}%).",
                    "latency_ms": float(doc.get("inference_latency_ms", 0.0)),
                    "meta": {"source_model": "GFS", "detections": int(n_det)},
                    "created_at": datetime.datetime.now(datetime.timezone.utc),
                }
            )

    return {
        "run_id": run_id,
        "init_time": init_dt.isoformat(),
        "status": "synced",
        "mean_confidence": float(doc["mean_confidence"]),
        "peak_p_bust": float(res.bust.max()),
        "detections": n_det,
    }


async def sync_latest_gfs(svc: RunService, db, settings: Settings, recompute: bool = False) -> dict:
    """Thread/async-safe lock wrapper that resolves and syncs the newest NOAA S3 GFS cycle."""
    target_hour = settings.TRAINED_CYCLE_HOUR if settings.RESTRICT_TO_TRAINED_CYCLE_HOUR else None
    async with _SYNC_LOCK:
        latest = await run_in_threadpool(resolve_latest_s3_cycle, target_hour)
        if latest is None:
            raise RuntimeError("No complete 10-day GFS cycle found on NOAA AWS S3.")
        run_id, init_dt = latest
        out = await sync_cycle(svc, db, settings, run_id, init_dt, recompute=recompute)
        out["cycle_hour_policy"] = (
            f"restricted_to_{target_hour:02d}z" if target_hour is not None else "all_cycles"
        )
        return out
