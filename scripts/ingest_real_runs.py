"""Stream real 10-day GFSv16 forecast cycles from NOAA AWS S3 (.idx byte-range)
into backend/artifacts/, run calibrated BustNet inference, and register them in MongoDB.

Usage:
    python scripts/ingest_real_runs.py [--recompute] [--latest]
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_GRIB_LOCK = threading.Lock()

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import cfgrib  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402
from motor.motor_asyncio import AsyncIOMotorClient  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.constants import C, H, LAMBDA_MIN, T, W, lat_vector, lon_vector  # noqa: E402
from app.db.indexes import ensure_schema  # noqa: E402
from app.services.run_service import RunService  # noqa: E402

LAT_GRID = lat_vector()
LON_GRID = lon_vector()

DEFAULT_CYCLES = [
    ("gfs_20261209_12z", datetime.datetime(2026, 12, 9, 12, 0, tzinfo=datetime.timezone.utc)),
    ("gfs_biparjoy_20230613_12z", datetime.datetime(2023, 6, 13, 12, 0, tzinfo=datetime.timezone.utc)),
    ("gfs_mocha_20230512_12z", datetime.datetime(2023, 5, 12, 12, 0, tzinfo=datetime.timezone.utc)),
]


def _gfs_patterns_for_lead(lead_day: int) -> list[tuple[str, str]]:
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


def _interp_to_india_south_up(field_2d: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    arr = np.asarray(field_2d, dtype=np.float32)
    la = np.asarray(lats, dtype=np.float64)
    lo = np.asarray(lons, dtype=np.float64)
    if lo.max() > 180.0 and LAMBDA_MIN >= 0.0:
        lo = np.where(lo > 180.0, lo - 360.0, lo)
    if la[0] > la[-1]:
        la = la[::-1]
        arr = arr[::-1, :]
    if lo[0] > lo[-1]:
        order = np.argsort(lo)
        lo = lo[order]
        arr = arr[:, order]
    interp = RegularGridInterpolator((la, lo), arr, method="linear", bounds_error=False, fill_value=None)
    yy, xx = np.meshgrid(LAT_GRID, LON_GRID, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], axis=-1)
    return interp(pts).reshape(H, W).astype(np.float32)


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


def _read_grib_vars(grib_path: Path) -> dict[str, np.ndarray]:
    extracted: dict[str, np.ndarray] = {}
    with _GRIB_LOCK:
        datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
        try:
            for ds in datasets:
                lat_c = "latitude" if "latitude" in ds.coords else "lat"
                lon_c = "longitude" if "longitude" in ds.coords else "lon"
                lats, lons = ds[lat_c].values, ds[lon_c].values
                for vname in ds.data_vars:
                    da = ds[vname]
                    cf = da.attrs.get("GRIB_shortName", vname).lower()
                    level_type = da.attrs.get("GRIB_typeOfLevel", "")
                    if "isobaricInhPa" in da.dims:
                        for lvl in np.atleast_1d(da.coords["isobaricInhPa"].values):
                            arr2d = np.squeeze(da.sel(isobaricInhPa=lvl).values)
                            if arr2d.ndim == 2:
                                key = f"{'gh' if cf in ('gh', 'z') else cf}{int(lvl)}"
                                extracted[key] = _interp_to_india_south_up(arr2d, lats, lons)
                        continue
                    arr = np.squeeze(da.values)
                    if arr.ndim != 2:
                        continue
                    level = da.attrs.get("GRIB_level", None)
                    key = cf
                    if cf in ("u", "v") and level is not None:
                        key = f"{cf}{int(level)}"
                    elif cf in ("gh", "z") and level is not None:
                        key = f"gh{int(level)}"
                    elif cf in ("tp", "apcp") and level_type == "surface":
                        key = "tp"
                    extracted[key] = _interp_to_india_south_up(arr, lats, lons)
        finally:
            for ds in datasets:
                ds.close()
    return extracted


def fetch_gfs_cycle(init_dt: datetime.datetime, tmp_dir: Path) -> np.ndarray:
    dstr = init_dt.strftime("%Y%m%d")
    cyc = f"{init_dt.hour:02d}"
    X_phys = np.zeros((T, C, H, W), dtype=np.float32)

    def _one_lead(lead_idx: int):
        lead_day = lead_idx + 1
        fhr = lead_day * 24
        url = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{dstr}/{cyc}/atmos/gfs.t{cyc}z.pgrb2.0p25.f{fhr:03d}"
        grib_f = tmp_dir / f"gfs_{dstr}_{cyc}z_f{fhr:03d}.grib2"
        try:
            if not _fetch_idx_grib_subset(url, _gfs_patterns_for_lead(lead_day), grib_f):
                raise RuntimeError(f"GFS .idx fetch failed: {url}")
            vmap = _read_grib_vars(grib_f)
            t2m = vmap.get("2t", vmap.get("t2m"))
            tp_cum = np.maximum(vmap.get("tp", np.zeros((H, W), dtype=np.float32)), 0.0)
            z500 = vmap.get("gh500", vmap.get("gh"))
            u850, v850 = vmap.get("u850"), vmap.get("v850")
            cape = np.maximum(vmap.get("cape", np.zeros((H, W), dtype=np.float32)), 0.0)
            prmsl = vmap.get("prmsl", vmap.get("msl"))
            u250, v250 = vmap.get("u250"), vmap.get("v250")
            if any(a is None for a in (t2m, z500, u850, v850, prmsl, u250, v250)):
                raise RuntimeError(f"Missing GRIB vars for {dstr} f{fhr:03d}: {list(vmap)}")
            mslp = prmsl / 100.0 if np.nanmean(prmsl) > 2000.0 else prmsl
            ws850 = np.sqrt(u850**2 + v850**2)
            z500_anom = z500 - 5820.0
            shear = np.sqrt((u250 - u850) ** 2 + (v250 - v850) ** 2)
            stack = np.stack([t2m, tp_cum, z500, u850, v850, ws850, cape, mslp, z500_anom, shear], axis=0)
            return lead_idx, stack.astype(np.float32)
        finally:
            grib_f.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=5) as ex:
        for lead_idx, stack in ex.map(_one_lead, range(T)):
            X_phys[lead_idx] = stack

    tp_cum_all = X_phys[:, 1].copy()
    for d_idx in range(1, T):
        X_phys[d_idx, 1] = np.maximum(tp_cum_all[d_idx] - tp_cum_all[d_idx - 1], 0.0)
    return np.expand_dims(X_phys, axis=0)  # [1, 10, 10, 128, 128]


def _resolve_latest_s3_cycle() -> tuple[str, datetime.datetime] | None:
    """Probe NOAA S3 for the most recent complete 10-day 00Z/06Z/12Z/18Z GFS cycle."""
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    for back_hours in range(6, 72, 6):
        cand = (now_utc - datetime.timedelta(hours=back_hours)).replace(minute=0, second=0, microsecond=0)
        cand = cand.replace(hour=(cand.hour // 6) * 6)
        dstr = cand.strftime("%Y%m%d")
        cyc = f"{cand.hour:02d}"
        url_f240 = (
            f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{dstr}/{cyc}/atmos/"
            f"gfs.t{cyc}z.pgrb2.0p25.f240.idx"
        )
        try:
            r = requests.head(url_f240, timeout=10)
            if r.status_code == 200:
                return f"gfs_{dstr}_{cyc}z", cand
        except Exception:
            continue
    return None


async def ingest_all(recompute: bool = False, include_latest: bool = False) -> int:
    settings = get_settings()
    client = AsyncIOMotorClient(settings.MONGO_URI, serverSelectionTimeoutMS=10000, uuidRepresentation="standard")
    await client.admin.command("ping")
    db = client[settings.MONGO_DB]
    await ensure_schema(db)

    svc = RunService(settings, db=db)
    svc.load_model()
    norm_src = BACKEND / "app" / "ml" / "norm_stats.json"

    cycles = list(DEFAULT_CYCLES)
    if include_latest:
        latest = _resolve_latest_s3_cycle()
        if latest and all(rid != latest[0] for rid, _ in cycles):
            cycles.insert(0, latest)

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        for run_id, init_dt in cycles:
            run_dir = settings.artifacts_path / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            x_path = run_dir / "X.npy"
            is_new = not x_path.exists()
            if is_new:
                print(f"[GFS] Streaming real 10-day cycle {run_id} ({init_dt.strftime('%Y-%m-%d %HZ')})...")
                X = fetch_gfs_cycle(init_dt, tmp_dir)
                np.save(x_path, X)
            shutil.copyfile(norm_src, run_dir / "norm_stats.json")

            if is_new or recompute or not (run_dir / "bust.npy").exists():
                for stale in ("bust.npy", "error.npy", "confidence.npy"):
                    (run_dir / stale).unlink(missing_ok=True)

            res = svc.get_result(run_id)
            doc = svc.run_document(run_id)
            doc["init_time"] = init_dt
            doc["source_model"] = "GFS"
            created_at = doc.pop("created_at")
            await db["forecast_runs"].update_one(
                {"run_id": run_id},
                {"$set": doc, "$setOnInsert": {"created_at": created_at}},
                upsert=True,
            )
            n_det = await svc.persist_detections(run_id)
            print(
                f"  -> {run_id}: mean_conf={doc['mean_confidence']:.2f}%, "
                f"peak_p_bust={float(res.bust.max()):.3f}, detections={n_det}"
            )

    client.close()
    print("REAL_GFS_INGEST_OK")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest NOAA S3 GFS cycles into AETHER-BUST.")
    parser.add_argument("--recompute", action="store_true", help="Re-run BustNet inference on cached X.npy cycles.")
    parser.add_argument("--latest", action="store_true", help="Also probe and ingest the latest NOAA S3 GFS cycle.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(ingest_all(recompute=args.recompute, include_latest=args.latest)))
