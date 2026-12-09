import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium", app_title="AETHER-BUST | Real NWP Training & Benchmark")


@app.cell
def _():
    import os
    import sys
    import json
    import time
    import math
    import shutil
    import datetime
    import zipfile
    import tarfile
    import subprocess
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor

    import marimo as mo
    return (
        Path,
        ThreadPoolExecutor,
        datetime,
        json,
        math,
        mo,
        os,
        shutil,
        subprocess,
        sys,
        tarfile,
        time,
        zipfile,
    )


@app.cell
def _(mo, shutil, subprocess, sys):
    # Ensure core scientific packages exist in the cloud container
    _required = [
        ("torch", "torch"),
        ("numpy", "numpy"),
        ("xarray", "xarray"),
        ("netCDF4", "netCDF4"),
        ("h5netcdf", "h5netcdf"),
        ("cdsapi", "cdsapi"),
        ("cfgrib", "cfgrib"),
        ("eccodes", "eccodes"),
        ("scipy", "scipy"),
        ("sklearn", "scikit-learn"),
        ("requests", "requests"),
    ]
    _missing = []
    for _mod, _pkg in _required:
        try:
            __import__(_mod)
        except Exception:
            _missing.append(_pkg)

    if _missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

    import numpy as np
    import requests
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import xarray as xr
    from scipy.interpolate import RegularGridInterpolator
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    # Enable TF32 for Blackwell / Ampere+ GPUs
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    _gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-ONLY"
    _vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    _disk_free_gb = shutil.disk_usage(".").free / (1024**3)

    _banner = mo.md(
        f"""
        # AETHER-BUST Phase 1: Real NWP Training, Calibration & Benchmark
        **Runtime:** `{_gpu_name}` ({_vram_gb:.1f} GB VRAM) | **CUDA:** `{torch.cuda.is_available()}` | **Free Disk:** `{_disk_free_gb:.1f} GB`
        """
    )
    _banner
    return (
        F,
        LogisticRegression,
        RegularGridInterpolator,
        average_precision_score,
        brier_score_loss,
        nn,
        np,
        requests,
        roc_auc_score,
        torch,
        xr,
    )


@app.cell
def _(Path, mo, os):
    # Interactive Controls (reactive Marimo widgets + explicit run buttons)
    corpus_mode_ui = mo.ui.dropdown(
        options={
            "Focused Extreme + Monsoon Corpus (2021-2023 GFSv16, Recommended)": "focused",
            "Full Multi-Year Daily Corpus (2021-04 to 2023-12)": "full",
            "Quick 5-Day Smoke Check (Jan 2023)": "smoke",
        },
        value="Focused Extreme + Monsoon Corpus (2021-2023 GFSv16, Recommended)",
        label="Corpus Scope",
    )
    cds_key_ui = mo.ui.text(
        value=os.environ.get("CDSAPI_KEY", ""),
        kind="password",
        label="Copernicus CDS API Key (or set CDSAPI_KEY env var)",
        full_width=True,
    )
    epochs_ui = mo.ui.slider(start=5, stop=60, step=5, value=25, label="Training Epochs")
    batch_size_ui = mo.ui.dropdown(
        options=["4", "8", "16", "32"],
        value="16",
        label="Batch Size (102 GB VRAM handles 16-32)",
    )
    lr_ui = mo.ui.dropdown(
        options=["1e-4", "3e-4", "5e-4", "1e-3"],
        value="3e-4",
        label="Peak Learning Rate",
    )
    work_dir_ui = mo.ui.text(
        value=str(Path("./aether_phase1_workspace").resolve()),
        label="Workspace Storage Directory",
        full_width=True,
    )

    btn_stage_data = mo.ui.run_button(label="1. Download & Build Real Tensors (GFS + GEFS + ERA5)")
    btn_train = mo.ui.run_button(label="2. Train BustNet on GPU (2021-22H1 Train / 2022H2 Val)")
    btn_eval = mo.ui.run_button(label="3. Calibrate (2022) & Evaluate Held-Out 2023 vs Baselines")

    mo.vstack(
        [
            mo.hstack([corpus_mode_ui, epochs_ui, batch_size_ui, lr_ui], widths="equal"),
            cds_key_ui,
            work_dir_ui,
            mo.hstack([btn_stage_data, btn_train, btn_eval], justify="start", gap=1.0),
        ]
    )
    return (
        batch_size_ui,
        btn_eval,
        btn_stage_data,
        btn_train,
        cds_key_ui,
        corpus_mode_ui,
        epochs_ui,
        lr_ui,
        work_dir_ui,
    )


@app.cell
def _(F, nn, np, torch):
    # Exact Domain Contract matching backend/app/constants.py, norm_stats.json, architecture.py, loss.py
    PHI_MIN, PHI_MAX = 6.0, 37.75
    LAMBDA_MIN, LAMBDA_MAX = 68.0, 99.75
    H, W = 128, 128
    T, C, V = 10, 10, 4
    SEED = 26079
    VAR_CODES = ("t2m", "tp", "z500", "ws850")
    CHANNEL_CODES = (
        "t2m",
        "tp",
        "z500",
        "u850",
        "v850",
        "ws850",
        "cape",
        "mslp",
        "z500_anom",
        "shear_850_250",
    )
    TAU = {"t2m": 3.0, "tp": 20.0, "z500": 60.0, "ws850": 5.0}
    W_CONF = {"t2m": 0.25, "tp": 0.35, "z500": 0.25, "ws850": 0.15}

    # Canonical MU / SIGMA (backend/app/ml/norm_stats.json)
    NORM_MU = np.array(
        [298.0, float(np.log1p(6.0)), 5820.0, 3.0, 1.0, 6.5, 800.0, 1008.0, 0.0, 12.0],
        dtype=np.float32,
    )
    NORM_SIGMA = np.array(
        [8.0, 0.95, 60.0, 5.0, 4.0, 3.0, 700.0, 6.0, 30.0, 6.0],
        dtype=np.float32,
    )

    # South-up coordinate vectors matching constants.py
    LAT_GRID = np.linspace(PHI_MIN, PHI_MAX, H, dtype=np.float32)
    LON_GRID = np.linspace(LAMBDA_MIN, LAMBDA_MAX, W, dtype=np.float32)

    class ConvBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.GroupNorm(8, out_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.GroupNorm(8, out_ch),
                nn.SiLU(inplace=True),
            )

        def forward(self, x):
            return self.conv(x)

    class UNetEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = ConvBlock(C, 64)
            self.down1 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(64, 128))
            self.down2 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(128, 256))
            self.down3 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(256, 256))
            self.down4 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(256, 256))

        def forward(self, x):
            s1 = self.stem(x)
            s2 = self.down1(s1)
            s3 = self.down2(s2)
            s4 = self.down3(s3)
            bot = self.down4(s4)
            return bot, s1, s2, s3, s4

    class ConvLSTMCell(nn.Module):
        def __init__(self, in_ch=256, hidden_ch=256, kernel_size=3):
            super().__init__()
            self.hidden_ch = hidden_ch
            self.conv = nn.Conv2d(
                in_ch + hidden_ch, 4 * hidden_ch, kernel_size, padding=kernel_size // 2
            )

        def forward(self, x, state):
            h, c = state
            gates = self.conv(torch.cat([x, h], dim=1))
            i, f, o, g = torch.split(gates, self.hidden_ch, dim=1)
            c_next = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h_next = torch.sigmoid(o) * torch.tanh(c_next)
            return h_next, c_next

    class TemporalSelfAttention(nn.Module):
        def __init__(self, d_model=256, nhead=8):
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, h_seq):
            b_sz, t_len, c_dim, h_dim, w_dim = h_seq.shape
            x = (
                h_seq.view(b_sz, t_len, c_dim, h_dim * w_dim)
                .permute(0, 3, 1, 2)
                .reshape(b_sz * h_dim * w_dim, t_len, c_dim)
            )
            causal_mask = torch.triu(
                torch.full((t_len, t_len), float("-inf"), device=x.device), diagonal=1
            )
            attn_out, _ = self.mha(x, x, x, attn_mask=causal_mask, need_weights=False)
            out = self.norm(x + attn_out)
            return (
                out.view(b_sz, h_dim * w_dim, t_len, c_dim)
                .permute(0, 2, 3, 1)
                .view(b_sz, t_len, c_dim, h_dim, w_dim)
            )

    class UNetDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.up4 = nn.ConvTranspose2d(256, 256, 2, stride=2)
            self.conv4 = ConvBlock(512, 256)
            self.up3 = nn.ConvTranspose2d(256, 256, 2, stride=2)
            self.conv3 = ConvBlock(512, 256)
            self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.conv2 = ConvBlock(256, 128)
            self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.conv1 = ConvBlock(128, 64)

        def forward(self, x, skips):
            s1, s2, s3, s4 = skips
            d = self.conv4(torch.cat([self.up4(x), s4], dim=1))
            d = self.conv3(torch.cat([self.up3(d), s3], dim=1))
            d = self.conv2(torch.cat([self.up2(d), s2], dim=1))
            return self.conv1(torch.cat([self.up1(d), s1], dim=1))

    class BustNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = UNetEncoder()
            self.lstm = ConvLSTMCell(256, 256)
            self.attn = TemporalSelfAttention(256, 8)
            self.decoder = UNetDecoder()
            self.head_bust = nn.Conv2d(64, V, kernel_size=1)
            self.head_error = nn.Conv2d(64, V, kernel_size=1)

        def forward(self, x):
            b_sz = x.shape[0]
            bots, skips_t = [], {1: [], 2: [], 3: [], 4: []}
            for t_idx in range(T):
                bot, s1, s2, s3, s4 = self.encoder(x[:, t_idx])
                bots.append(bot)
                skips_t[1].append(s1)
                skips_t[2].append(s2)
                skips_t[3].append(s3)
                skips_t[4].append(s4)

            lstm_out = []
            h = torch.zeros(b_sz, 256, 8, 8, device=x.device, dtype=x.dtype)
            c = torch.zeros(b_sz, 256, 8, 8, device=x.device, dtype=x.dtype)
            for t_idx in range(T):
                h, c = self.lstm(bots[t_idx], (h, c))
                lstm_out.append(h)

            a_seq = self.attn(torch.stack(lstm_out, dim=1))

            yb_out, ye_out = [], []
            for t_idx in range(T):
                d = self.decoder(
                    a_seq[:, t_idx],
                    (skips_t[1][t_idx], skips_t[2][t_idx], skips_t[3][t_idx], skips_t[4][t_idx]),
                )
                yb_out.append(torch.sigmoid(self.head_bust(d)))
                ye_out.append(F.softplus(self.head_error(d)))

            return {"bust": torch.stack(yb_out, dim=1), "error": torch.stack(ye_out, dim=1)}

    class MultiTaskBustLoss(nn.Module):
        def __init__(self, alpha=0.75, gamma=2.0, lam_hit=1.0, lam_all=0.1, beta_cls=1.0, beta_reg=0.5):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.lam_hit = lam_hit
            self.lam_all = lam_all
            self.beta_cls = beta_cls
            self.beta_reg = beta_reg
            self.w_v = torch.tensor([W_CONF[v] for v in VAR_CODES], dtype=torch.float32)
            self.tau = torch.tensor([TAU[v] for v in VAR_CODES], dtype=torch.float32)

        def forward(self, yb_pred, ye_pred, yb_true, ye_true):
            dev = yb_pred.device
            w_v = self.w_v.to(dev).view(1, 1, V, 1, 1)
            tau = self.tau.to(dev).view(1, 1, V, 1, 1)

            yb_c = yb_pred.float().clamp(1e-6, 1.0 - 1e-6)
            bce = F.binary_cross_entropy(yb_c, yb_true.float(), reduction="none")
            p_t = torch.where(yb_true == 1, yb_c, 1.0 - yb_c)
            alpha_t = torch.where(yb_true == 1, self.alpha, 1.0 - self.alpha)
            l_cls_v = (alpha_t * torch.pow(1.0 - p_t, self.gamma) * bce).mean(dim=(0, 1, 3, 4))

            mae = torch.abs(ye_pred.float() / tau - ye_true.float() / tau)
            hit_mask = (yb_true == 1).float()
            mae_hit = (mae * hit_mask).sum(dim=(0, 1, 3, 4)) / (hit_mask.sum(dim=(0, 1, 3, 4)) + 1e-8)
            mae_all = mae.mean(dim=(0, 1, 3, 4))
            l_reg_v = self.lam_hit * mae_hit + self.lam_all * mae_all

            return (
                self.beta_cls * (w_v.squeeze() * l_cls_v).sum()
                + self.beta_reg * (w_v.squeeze() * l_reg_v).sum()
            )

    return (
        BustNet,
        C,
        CHANNEL_CODES,
        H,
        LAMBDA_MAX,
        LAMBDA_MIN,
        LAT_GRID,
        LON_GRID,
        MultiTaskBustLoss,
        NORM_MU,
        NORM_SIGMA,
        PHI_MAX,
        PHI_MIN,
        SEED,
        T,
        TAU,
        V,
        VAR_CODES,
        W,
        W_CONF,
    )


@app.cell
def _(datetime):
    # Strictly Non-Leaked Time Splits with >= 10-Day Purge Buffers
    def _range_dates(start_str: str, end_str: str):
        d0 = datetime.date.fromisoformat(start_str)
        d1 = datetime.date.fromisoformat(end_str)
        out = []
        cur = d0
        while cur <= d1:
            out.append(cur)
            cur += datetime.timedelta(days=1)
        return out

    def build_split_calendar(scope: str):
        """Returns {'train': [...], 'val': [...], 'test': [...], 'case_studies': {...}}."""
        if scope == "smoke":
            return {
                "train": _range_dates("2023-01-01", "2023-01-02"),
                "val": _range_dates("2023-01-13", "2023-01-13"),
                "test": _range_dates("2023-01-24", "2023-01-25"),
                "case_studies": {"Jan2023_Sample": ("2023-01-24", "2023-01-25")},
            }

        if scope == "full":
            # NOAA GFS S3 archive starts 2021-01-01; GFS v16 operational physics started 2021-03-22.
            # Train: 2021-04-01 .. 2022-07-31 | Val: 2022-08-15 .. 2022-12-20 | Test: 2023-01-15 .. 2023-12-20
            return {
                "train": _range_dates("2021-04-01", "2022-07-31"),
                "val": _range_dates("2022-08-15", "2022-12-20"),
                "test": _range_dates("2023-01-15", "2023-12-20"),
                "case_studies": {
                    "Cyclone_Mocha_2023": ("2023-05-05", "2023-05-15"),
                    "Cyclone_Biparjoy_2023": ("2023-06-05", "2023-06-16"),
                    "Monsoon_Peak_Jul2023": ("2023-07-05", "2023-07-25"),
                    "Cyclone_Michaung_2023": ("2023-11-28", "2023-12-06"),
                },
            }

        # Default: Focused Extreme Cyclones + Monsoon + Western Disturbances (2021-2023 GFS v16, ~220 cycles)
        train_dates = (
            _range_dates("2021-05-12", "2021-05-28")   # Cyclones Tauktae + Yaas
            + _range_dates("2021-06-20", "2021-08-31") # Peak Monsoon 2021
            + _range_dates("2021-09-22", "2021-10-05") # Cyclones Gulab + Shaheen
            + _range_dates("2021-12-01", "2021-12-10") # Cyclone Jawad / Winter trough
            + _range_dates("2022-05-04", "2022-05-14") # Cyclone Asani
            + _range_dates("2022-06-15", "2022-07-31") # Peak Monsoon 2022
        )
        val_dates = (
            _range_dates("2022-08-15", "2022-09-10")   # Late Monsoon 2022 (15d purge after July)
            + _range_dates("2022-10-20", "2022-10-28") # Cyclone Sitrang
            + _range_dates("2022-12-04", "2022-12-12") # Cyclone Mandous
        )
        test_dates = (
            _range_dates("2023-01-15", "2023-01-25")   # Winter Western Disturbance (30d+ purge after Mandous)
            + _range_dates("2023-05-05", "2023-05-15") # Cyclone Mocha
            + _range_dates("2023-06-05", "2023-06-16") # Cyclone Biparjoy
            + _range_dates("2023-07-05", "2023-07-25") # Monsoon North-India floods
            + _range_dates("2023-11-28", "2023-12-06") # Cyclone Michaung
        )
        return {
            "train": train_dates,
            "val": val_dates,
            "test": test_dates,
            "case_studies": {
                "Cyclone_Mocha_2023": ("2023-05-05", "2023-05-15"),
                "Cyclone_Biparjoy_2023": ("2023-06-05", "2023-06-16"),
                "Monsoon_Peak_Jul2023": ("2023-07-05", "2023-07-25"),
                "Cyclone_Michaung_2023": ("2023-11-28", "2023-12-06"),
            },
        }

    return (build_split_calendar,)


@app.cell
def _(
    C,
    H,
    LAMBDA_MAX,
    LAMBDA_MIN,
    LAT_GRID,
    LON_GRID,
    Path,
    PHI_MAX,
    PHI_MIN,
    RegularGridInterpolator,
    T,
    TAU,
    ThreadPoolExecutor,
    V,
    VAR_CODES,
    W,
    datetime,
    json,
    np,
    os,
    requests,
    tarfile,
    xr,
    zipfile,
):
    # Real GFS + GEFS + ERA5 .idx Streaming Downloader & Physics Tensor Builder

    def _gfs_patterns_for_lead(lead_day: int):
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

    GEFS_SPREAD_PATTERNS = [
        (":TMP:2 m above ground:", "t2m"),
        (":APCP:surface:", "tp"),
        (":HGT:500 mb:", "z500"),
        (":UGRD:850 mb:", "u850"),
        (":VGRD:850 mb:", "v850"),
    ]

    def _unpack_if_archive(filepath: Path):
        if not filepath.exists():
            return
        with open(filepath, "rb") as fh:
            head = fh.read(512)
        if b"<html" in head.lower() or b"<!doctype" in head.lower():
            raise RuntimeError(f"CDS returned HTML error for {filepath.name}")
        if zipfile.is_zipfile(filepath):
            with zipfile.ZipFile(filepath, "r") as zf:
                nc_members = [m for m in zf.namelist() if m.endswith(".nc")]
                if not nc_members:
                    raise RuntimeError(f"No .nc inside zip {filepath.name}")
                if len(nc_members) == 1:
                    ext = zf.extract(nc_members[0], path=filepath.parent)
                    os.replace(ext, filepath)
                else:
                    # Merge multiple ERA5 stream NetCDFs (instant + accum)
                    parts = []
                    for m in nc_members:
                        ext = Path(zf.extract(m, path=filepath.parent))
                        parts.append(xr.open_dataset(ext, engine="h5netcdf"))
                    merged = xr.merge(parts, compat="override")
                    merged.to_netcdf(filepath.with_suffix(".merged.nc"), engine="h5netcdf")
                    for p_ds in parts:
                        p_ds.close()
                    for m in nc_members:
                        (filepath.parent / m).unlink(missing_ok=True)
                    os.replace(filepath.with_suffix(".merged.nc"), filepath)
            return
        try:
            if tarfile.is_tarfile(filepath):
                with tarfile.open(filepath, "r") as tf:
                    name = tf.getnames()[0]
                    tf.extract(name, path=filepath.parent)
                    os.replace(filepath.parent / name, filepath)
        except Exception:
            pass

    def _find_coord(ds, candidates):
        for name in candidates:
            if name in ds.coords or name in ds.dims:
                return name
        raise KeyError(f"Missing coord from {candidates}, got {list(ds.coords)}")

    def _interp_to_india_south_up(field_2d: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Regrid any [lat, lon] field onto exact [128, 128] south-up LAT_GRID x LON_GRID."""
        arr = np.asarray(field_2d, dtype=np.float32)
        la = np.asarray(lats, dtype=np.float64)
        lo = np.asarray(lons, dtype=np.float64)
        # Convert 0..360 longitudes if needed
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

    def _fetch_idx_grib_subset(base_url: str, patterns, tmp_grib: Path) -> bool:
        """Download ONLY matching GRIB2 messages using NOAA .idx byte-range requests."""
        idx_url = base_url + ".idx"
        r_idx = requests.get(idx_url, timeout=20)
        if r_idx.status_code != 200:
            return False
        lines = [ln for ln in r_idx.text.strip().splitlines() if ln.strip()]
        entries = []
        for idx_i, line in enumerate(lines):
            parts = line.split(":")
            if len(parts) < 6:
                continue
            start_b = int(parts[1])
            end_b = int(lines[idx_i + 1].split(":")[1]) - 1 if idx_i + 1 < len(lines) else None
            entries.append((start_b, end_b, line))

        selected_ranges = []
        matched_tags = set()
        for start_b, end_b, line in entries:
            for pat, tag in patterns:
                if pat in line and tag not in matched_tags:
                    selected_ranges.append((start_b, end_b))
                    matched_tags.add(tag)
                    break

        if not selected_ranges:
            return False

        tmp_grib.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp_grib, "wb") as out_f:
            for s_b, e_b in selected_ranges:
                hdr = {"Range": f"bytes={s_b}-{e_b}" if e_b is not None else f"bytes={s_b}-"}
                r_bin = requests.get(base_url, headers=hdr, timeout=45)
                r_bin.raise_for_status()
                out_f.write(r_bin.content)
        return True

    def _read_grib_vars(grib_path: Path) -> dict:
        import cfgrib

        datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
        extracted = {}
        try:
            for ds in datasets:
                lat_c = "latitude" if "latitude" in ds.coords else "lat"
                lon_c = "longitude" if "longitude" in ds.coords else "lon"
                lats = ds[lat_c].values
                lons = ds[lon_c].values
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

    def _fetch_gfs_cycle(init_date, tmp_dir: Path):
        """Download & parse 10-day GFS 12Z forecast into [10, 10, 128, 128] south-up physical units."""
        dstr = init_date.strftime("%Y%m%d")
        X_phys = np.zeros((T, C, H, W), dtype=np.float32)

        def _one_lead(lead_idx):
            lead_day = lead_idx + 1
            fhr = lead_day * 24
            urls = [
                f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{dstr}/12/atmos/gfs.t12z.pgrb2.0p25.f{fhr:03d}",
                f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{dstr}/12/gfs.t12z.pgrb2.0p25.f{fhr:03d}",
            ]
            grib_f = tmp_dir / f"gfs_{dstr}_f{fhr:03d}.grib2"
            try:
                ok = False
                pats = _gfs_patterns_for_lead(lead_day)
                for url in urls:
                    if _fetch_idx_grib_subset(url, pats, grib_f):
                        ok = True
                        break
                if not ok:
                    return lead_idx, None
                vmap = _read_grib_vars(grib_f)
                t2m = vmap.get("2t", vmap.get("t2m"))
                tp_cum = np.maximum(vmap.get("tp", np.zeros((H, W), dtype=np.float32)), 0.0)
                z500 = vmap.get("gh500", vmap.get("gh"))
                u850 = vmap.get("u850")
                v850 = vmap.get("v850")
                cape = np.maximum(vmap.get("cape", np.zeros((H, W), dtype=np.float32)), 0.0)
                prmsl = vmap.get("prmsl", vmap.get("msl"))
                u250 = vmap.get("u250")
                v250 = vmap.get("v250")
                if any(a is None for a in (t2m, z500, u850, v850, prmsl, u250, v250)):
                    return lead_idx, None

                mslp = prmsl / 100.0 if np.nanmean(prmsl) > 2000.0 else prmsl
                ws850 = np.sqrt(u850**2 + v850**2)
                z500_anom = z500 - 5820.0
                shear = np.sqrt((u250 - u850) ** 2 + (v250 - v850) ** 2)
                stack = np.stack(
                    [t2m, tp_cum, z500, u850, v850, ws850, cape, mslp, z500_anom, shear], axis=0
                ).astype(np.float32)
                return lead_idx, stack
            finally:
                grib_f.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=5) as ex:
            results = list(ex.map(_one_lead, range(T)))

        for lead_idx, stack in results:
            if stack is None:
                return None
            X_phys[lead_idx] = stack

        # Convert cumulative 0..d-day APCP into exact 24h precipitation (day d - day d-1)
        tp_cum_all = X_phys[:, 1].copy()
        for d_idx in range(1, T):
            X_phys[d_idx, 1] = np.maximum(tp_cum_all[d_idx] - tp_cum_all[d_idx - 1], 0.0)
        return X_phys

    def _fetch_gefs_spread_cycle(init_date, tmp_dir: Path):
        """Download GEFS ensemble spread (gespr) for [10, 4, 128, 128] matching VAR_CODES."""
        dstr = init_date.strftime("%Y%m%d")
        spr_cube = np.full((T, V, H, W), np.nan, dtype=np.float32)

        def _one_lead(lead_idx):
            fhr = (lead_idx + 1) * 24
            urls = [
                f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{dstr}/12/atmos/pgrb2ap5/gespr.t12z.pgrb2a.0p50.f{fhr:03d}",
                f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{dstr}/12/pgrb2ap5/gespr.t12z.pgrb2a.0p50.f{fhr:03d}",
            ]
            grib_f = tmp_dir / f"gefs_spr_{dstr}_f{fhr:03d}.grib2"
            try:
                ok = False
                for u in urls:
                    if _fetch_idx_grib_subset(u, GEFS_SPREAD_PATTERNS, grib_f):
                        ok = True
                        break
                if not ok:
                    return lead_idx, None
                vmap = _read_grib_vars(grib_f)
                t2m_s = vmap.get("2t", vmap.get("t2m"))
                tp_s = vmap.get("tp", np.zeros((H, W), dtype=np.float32))
                z500_s = vmap.get("gh500", vmap.get("gh"))
                u850_s = vmap.get("u850", np.zeros((H, W), dtype=np.float32))
                v850_s = vmap.get("v850", np.zeros((H, W), dtype=np.float32))
                if t2m_s is None or z500_s is None:
                    return lead_idx, None
                ws850_s = np.sqrt(u850_s**2 + v850_s**2)
                return lead_idx, np.stack([t2m_s, tp_s, z500_s, ws850_s], axis=0).astype(np.float32)
            finally:
                grib_f.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=5) as ex:
            results = list(ex.map(_one_lead, range(T)))

        valid_any = False
        for lead_idx, arr in results:
            if arr is not None:
                spr_cube[lead_idx] = arr
                valid_any = True
        return spr_cube if valid_any else None

    def ensure_era5_for_dates(dates, era5_dir: Path, cds_key: str):
        """Download minimal monthly ERA5 NetCDFs covering `dates` (instant 12Z + 24h precip)."""
        import cdsapi

        if cds_key.strip():
            rc_path = Path.home() / ".cdsapirc"
            rc_path.write_text(
                f"url: https://cds.climate.copernicus.eu/api\nkey: {cds_key.strip()}\n",
                encoding="utf-8",
            )
        client = cdsapi.Client(quiet=True)

        # Every init date looks ahead T=10 days for ground-truth verification
        needed_days_by_month = {}
        for d in dates:
            for lead in range(1, T + 1):
                vd = d + datetime.timedelta(days=lead)
                needed_days_by_month.setdefault((vd.year, vd.month), set()).add(f"{vd.day:02d}")
                vd_prev = vd - datetime.timedelta(days=1)
                needed_days_by_month.setdefault((vd_prev.year, vd_prev.month), set()).add(f"{vd_prev.day:02d}")

        era5_dir.mkdir(parents=True, exist_ok=True)
        for yr, mo_num in sorted(needed_days_by_month):
            mstr = f"{mo_num:02d}"
            sfc_f = era5_dir / f"era5_sfc_inst_{yr}_{mstr}.nc"
            tp_f = era5_dir / f"era5_tp_hourly_{yr}_{mstr}.nc"
            pl_f = era5_dir / f"era5_pl_inst_{yr}_{mstr}.nc"
            area = [PHI_MAX, LAMBDA_MIN, PHI_MIN, LAMBDA_MAX]
            days_needed = sorted(needed_days_by_month[(yr, mo_num)])

            if not sfc_f.exists():
                print(f"[ERA5] Requesting 2m temp {yr}-{mstr} ({len(days_needed)} days)...")
                client.retrieve(
                    "reanalysis-era5-single-levels",
                    {
                        "product_type": "reanalysis",
                        "data_format": "netcdf",
                        "download_format": "uncompressed",
                        "variable": ["2m_temperature"],
                        "year": str(yr),
                        "month": mstr,
                        "day": days_needed,
                        "time": ["12:00"],
                        "area": area,
                    },
                    str(sfc_f),
                )
                _unpack_if_archive(sfc_f)

            if not tp_f.exists():
                print(f"[ERA5] Requesting hourly precip {yr}-{mstr} ({len(days_needed)} days)...")
                client.retrieve(
                    "reanalysis-era5-single-levels",
                    {
                        "product_type": "reanalysis",
                        "data_format": "netcdf",
                        "download_format": "uncompressed",
                        "variable": ["total_precipitation"],
                        "year": str(yr),
                        "month": mstr,
                        "day": days_needed,
                        "time": [f"{hh:02d}:00" for hh in range(24)],
                        "area": area,
                    },
                    str(tp_f),
                )
                _unpack_if_archive(tp_f)

            if not pl_f.exists():
                print(f"[ERA5] Requesting 500/850 hPa fields {yr}-{mstr} ({len(days_needed)} days)...")
                client.retrieve(
                    "reanalysis-era5-pressure-levels",
                    {
                        "product_type": "reanalysis",
                        "data_format": "netcdf",
                        "download_format": "uncompressed",
                        "variable": ["geopotential", "u_component_of_wind", "v_component_of_wind"],
                        "pressure_level": ["500", "850"],
                        "year": str(yr),
                        "month": mstr,
                        "day": days_needed,
                        "time": ["12:00"],
                        "area": area,
                    },
                    str(pl_f),
                )
                _unpack_if_archive(pl_f)

    def _extract_era5_truth(init_date, era5_cache: dict) -> np.ndarray:
        """Build ERA5 truth tensor [10, 4, 128, 128] in exact physical units (K, mm/24h, gpm, m/s)."""
        Y_truth = np.zeros((T, V, H, W), dtype=np.float32)

        def _get_ds(kind, yr, mo_num):
            k = (kind, yr, mo_num)
            if k not in era5_cache:
                raise FileNotFoundError(f"Missing cached ERA5 {k}")
            return era5_cache[k]

        for lead_idx in range(T):
            vdate = init_date + datetime.timedelta(days=lead_idx + 1)
            t_str = vdate.strftime("%Y-%m-%dT12:00:00")

            ds_sfc = _get_ds("sfc", vdate.year, vdate.month)
            ds_pl = _get_ds("pl", vdate.year, vdate.month)
            tc_s = _find_coord(ds_sfc, ("valid_time", "time"))
            lat_s = _find_coord(ds_sfc, ("latitude", "lat"))
            lon_s = _find_coord(ds_sfc, ("longitude", "lon"))

            da_t2m = ds_sfc["t2m"].sel({tc_s: t_str}, method="nearest")
            if "expver" in da_t2m.dims:
                da_t2m = da_t2m.mean(dim="expver", skipna=True)
            t2m = _interp_to_india_south_up(da_t2m.values, ds_sfc[lat_s].values, ds_sfc[lon_s].values)

            # Sum 24 hourly ERA5 accumulations ending at 12:00 UTC on valid date (m -> mm via *1000)
            t_end = datetime.datetime(vdate.year, vdate.month, vdate.day, 12, 0)
            t_start = t_end - datetime.timedelta(hours=23)
            tp_sum_raw = None
            for yr_m, mo_m in sorted({(t_start.year, t_start.month), (t_end.year, t_end.month)}):
                ds_tp = _get_ds("tp", yr_m, mo_m)
                tc_tp = _find_coord(ds_tp, ("valid_time", "time"))
                lat_tp = _find_coord(ds_tp, ("latitude", "lat"))
                lon_tp = _find_coord(ds_tp, ("longitude", "lon"))
                da_sub = ds_tp["tp"].sel(
                    {tc_tp: slice(t_start.strftime("%Y-%m-%dT%H:%M:%S"), t_end.strftime("%Y-%m-%dT%H:%M:%S"))}
                )
                if da_sub[tc_tp].size == 0:
                    continue
                if "expver" in da_sub.dims:
                    da_sub = da_sub.mean(dim="expver", skipna=True)
                part_sum = np.maximum(da_sub.sum(dim=tc_tp).values * 1000.0, 0.0)
                part_grid = _interp_to_india_south_up(part_sum, ds_tp[lat_tp].values, ds_tp[lon_tp].values)
                tp_sum_raw = part_grid if tp_sum_raw is None else (tp_sum_raw + part_grid)
            if tp_sum_raw is None:
                tp_sum_raw = np.zeros((H, W), dtype=np.float32)

            tc_p = _find_coord(ds_pl, ("valid_time", "time"))
            lc_p = _find_coord(ds_pl, ("pressure_level", "level", "isobaricInhPa"))
            lat_p = _find_coord(ds_pl, ("latitude", "lat"))
            lon_p = _find_coord(ds_pl, ("longitude", "lon"))

            def _pl_2d(var, lvl):
                da = ds_pl[var].sel({tc_p: t_str, lc_p: lvl}, method="nearest")
                if "expver" in da.dims:
                    da = da.mean(dim="expver", skipna=True)
                return _interp_to_india_south_up(da.values, ds_pl[lat_p].values, ds_pl[lon_p].values)

            # ERA5 geopotential z is m^2/s^2 -> convert to gpm by / 9.80665
            z500 = _pl_2d("z", 500) / 9.80665
            u850 = _pl_2d("u", 850)
            v850 = _pl_2d("v", 850)
            ws850 = np.sqrt(u850**2 + v850**2)

            Y_truth[lead_idx] = np.stack([t2m, tp_sum_raw, z500, ws850], axis=0).astype(np.float32)

        return Y_truth

    def stage_real_corpus(split_cal: dict, work_dir: Path, cds_key: str, progress_cb=None) -> dict:
        """Downloads & builds real GFS + GEFS + ERA5 cycle tensors on disk, cleaning raw GRIBs."""
        era5_dir = work_dir / "raw_era5"
        tmp_dir = work_dir / "tmp_grib"
        proc_dir = work_dir / "processed_corpus"
        proc_dir.mkdir(parents=True, exist_ok=True)

        all_dates = split_cal["train"] + split_cal["val"] + split_cal["test"]
        ensure_era5_for_dates(all_dates, era5_dir, cds_key)

        era5_cache = {}
        for nc_file in era5_dir.glob("*.nc"):
            parts = nc_file.stem.split("_")
            # era5_sfc_inst_2023_05 / era5_tp_hourly_2023_05 / era5_pl_inst_2023_05
            kind = parts[1]
            yr, mo_num = int(parts[-2]), int(parts[-1])
            era5_cache[(kind, yr, mo_num)] = xr.open_dataset(nc_file, engine="h5netcdf")

        manifest = {"splits": {"train": [], "val": [], "test": []}, "failed": [], "base_rates": {}}
        tau_vec = np.array([TAU[v] for v in VAR_CODES], dtype=np.float32).reshape(1, V, 1, 1)

        total = len(all_dates)
        done = 0
        pos_counts = np.zeros(V, dtype=np.float64)
        tot_counts = 0

        try:
            for split_name in ("train", "val", "test"):
                split_dir = proc_dir / split_name
                split_dir.mkdir(parents=True, exist_ok=True)
                for init_d in split_cal[split_name]:
                    dstr = init_d.strftime("%Y%m%d")
                    cdir = split_dir / f"real_{dstr}"
                    x_f = cdir / "X.npy"
                    yb_f = cdir / "Yb_true.npy"
                    ye_f = cdir / "Ye_true.npy"
                    spr_f = cdir / "gefs_spread.npy"

                    if x_f.exists() and yb_f.exists() and ye_f.exists():
                        yb_loaded = np.load(yb_f)
                        pos_counts += yb_loaded.sum(axis=(0, 2, 3))
                        tot_counts += yb_loaded.shape[0] * yb_loaded.shape[2] * yb_loaded.shape[3]
                        manifest["splits"][split_name].append(str(cdir))
                        done += 1
                        if progress_cb:
                            progress_cb(done, total, f"{split_name}/{dstr} (cached)")
                        continue

                    try:
                        X_phys = _fetch_gfs_cycle(init_d, tmp_dir)
                        if X_phys is None:
                            manifest["failed"].append(f"{dstr}: GFS missing")
                            done += 1
                            continue
                        Y_truth = _extract_era5_truth(init_d, era5_cache)
                        # Target forecasts in X_phys are channels [t2m=0, tp=1, z500=2, ws850=5]
                        F_targets = X_phys[:, [0, 1, 2, 5], :, :]
                        Ye = np.abs(F_targets - Y_truth).astype(np.float32)
                        Yb = (Ye > tau_vec).astype(np.float32)

                        cdir.mkdir(parents=True, exist_ok=True)
                        np.save(x_f, X_phys)
                        np.save(yb_f, Yb)
                        np.save(ye_f, Ye)
                        np.save(y_t := cdir / "Y_truth.npy", Y_truth)
                        del y_t

                        # Collect GEFS ensemble spread for baseline comparison on val/test
                        if split_name in ("val", "test"):
                            gefs_spr = _fetch_gefs_spread_cycle(init_d, tmp_dir)
                            if gefs_spr is not None:
                                np.save(spr_f, gefs_spr)

                        pos_counts += Yb.sum(axis=(0, 2, 3))
                        tot_counts += Yb.shape[0] * Yb.shape[2] * Yb.shape[3]
                        manifest["splits"][split_name].append(str(cdir))
                    except Exception as exc:
                        manifest["failed"].append(f"{dstr}: {exc}")

                    done += 1
                    if progress_cb:
                        progress_cb(done, total, f"{split_name}/{dstr}")
        finally:
            for ds in era5_cache.values():
                ds.close()

        if tot_counts > 0:
            manifest["base_rates"] = {
                VAR_CODES[i]: float(pos_counts[i] / tot_counts) for i in range(V)
            }
        manifest_path = proc_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    return (stage_real_corpus,)


@app.cell
def _(
    Path,
    btn_stage_data,
    build_split_calendar,
    cds_key_ui,
    corpus_mode_ui,
    mo,
    stage_real_corpus,
    work_dir_ui,
):
    staging_summary = None
    if btn_stage_data.value:
        _cal = build_split_calendar(corpus_mode_ui.value)
        _total_cycles = len(_cal["train"]) + len(_cal["val"]) + len(_cal["test"])
        with mo.status.progress_bar(total=_total_cycles, title="Staging Real GFS + GEFS + ERA5") as _bar:
            def _cb(_done, _tot, _msg):
                _bar.update(increment=1, subtitle=_msg)

            staging_summary = stage_real_corpus(
                _cal,
                Path(work_dir_ui.value),
                cds_key_ui.value,
                progress_cb=_cb,
            )
        _counts = {k: len(v) for k, v in staging_summary["splits"].items()}
        _out = mo.md(
            f"""
            ### Dataset Staging Complete
            - **Ready Cycles:** Train `{_counts['train']}` | Val `{_counts['val']}` | Held-Out Test `{_counts['test']}`
            - **Failed / Unavailable:** `{len(staging_summary['failed'])}`
            - **Measured Empirical Bust Base Rates:** `{staging_summary['base_rates']}`
            """
        )
    else:
        _manifest_file = Path(work_dir_ui.value) / "processed_corpus" / "manifest.json"
        if _manifest_file.exists():
            import json as _json
            staging_summary = _json.loads(_manifest_file.read_text(encoding="utf-8"))
            _counts = {k: len(v) for k, v in staging_summary["splits"].items()}
            _out = mo.callout(
                mo.md(
                    f"Loaded cached corpus manifest: Train `{_counts['train']}` | Val `{_counts['val']}` | Test `{_counts['test']}` | Base Rates `{staging_summary['base_rates']}`"
                ),
                kind="info",
            )
        else:
            _out = mo.callout(
                mo.md("Click **1. Download & Build Real Tensors** above to stage real GFS + GEFS + ERA5 data."),
                kind="neutral",
            )
    _out
    return (staging_summary,)


@app.cell
def _(
    BustNet,
    C,
    MultiTaskBustLoss,
    NORM_MU,
    NORM_SIGMA,
    Path,
    SEED,
    VAR_CODES,
    average_precision_score,
    batch_size_ui,
    brier_score_loss,
    btn_train,
    epochs_ui,
    json,
    lr_ui,
    mo,
    np,
    staging_summary,
    time,
    torch,
    work_dir_ui,
):
    train_report = None
    if btn_train.value:
        if not staging_summary or not staging_summary["splits"]["train"]:
            _train_view = mo.callout(mo.md("No training cycles staged yet. Run Step 1 first."), kind="warn")
        else:
            class _RealNpyDataset(torch.utils.data.Dataset):
                def __init__(self, dirs):
                    self.dirs = [Path(d) for d in dirs]
                    self.mu = NORM_MU.reshape(1, C, 1, 1)
                    self.sigma = NORM_SIGMA.reshape(1, C, 1, 1)

                def __len__(self):
                    return len(self.dirs)

                def __getitem__(self, idx):
                    d = self.dirs[idx]
                    x = np.load(d / "X.npy").astype(np.float32)
                    yb = np.load(d / "Yb_true.npy").astype(np.float32)
                    ye = np.load(d / "Ye_true.npy").astype(np.float32)
                    # Canonical normalization (TRD 2.2.1): log1p(tp) then fixed MU/SIGMA
                    x[:, 1] = np.log1p(np.maximum(x[:, 1], 0.0))
                    x = (x - self.mu) / self.sigma
                    return torch.from_numpy(x), torch.from_numpy(yb), torch.from_numpy(ye)

            torch.manual_seed(SEED)
            np.random.seed(SEED)
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _use_bf16 = _device.type == "cuda" and torch.cuda.is_bf16_supported()
            _amp_dtype = torch.bfloat16 if _use_bf16 else (torch.float16 if _device.type == "cuda" else None)

            _bs = int(batch_size_ui.value)
            _epochs = int(epochs_ui.value)
            _lr = float(lr_ui.value)

            _train_ds = _RealNpyDataset(staging_summary["splits"]["train"])
            _val_dirs = staging_summary["splits"]["val"] or staging_summary["splits"]["train"][-2:]
            _val_ds = _RealNpyDataset(_val_dirs)

            _train_loader = torch.utils.data.DataLoader(
                _train_ds, batch_size=_bs, shuffle=True, num_workers=4, pin_memory=(_device.type == "cuda")
            )
            _val_loader = torch.utils.data.DataLoader(
                _val_ds, batch_size=_bs, shuffle=False, num_workers=2, pin_memory=(_device.type == "cuda")
            )

            _model = BustNet().to(_device)
            _criterion = MultiTaskBustLoss()
            _opt = torch.optim.AdamW(_model.parameters(), lr=_lr, weight_decay=1e-4)
            _sched = torch.optim.lr_scheduler.OneCycleLR(
                _opt, max_lr=_lr, total_steps=max(1, _epochs * len(_train_loader)), pct_start=0.15
            )
            _scaler = torch.amp.GradScaler("cuda", enabled=(_amp_dtype is torch.float16))

            _weights_dir = Path(work_dir_ui.value) / "weights"
            _weights_dir.mkdir(parents=True, exist_ok=True)
            _best_ckpt = _weights_dir / "bustnet_real_best.pt"

            _best_val_loss = float("inf")
            _history = []
            _t0 = time.perf_counter()

            with mo.status.progress_bar(total=_epochs, title="Training BustNet on GPU") as _pbar:
                for _ep in range(1, _epochs + 1):
                    _model.train()
                    _tr_loss = 0.0
                    for _x, _yb, _ye in _train_loader:
                        _x, _yb, _ye = _x.to(_device), _yb.to(_device), _ye.to(_device)
                        _opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device_type=_device.type, dtype=_amp_dtype, enabled=(_amp_dtype is not None)):
                            _out = _model(_x)
                            _loss = _criterion(_out["bust"], _out["error"], _yb, _ye)
                        if _amp_dtype is torch.float16:
                            _scaler.scale(_loss).backward()
                            _scaler.unscale_(_opt)
                            torch.nn.utils.clip_grad_norm_(_model.parameters(), 1.0)
                            _scaler.step(_opt)
                            _scaler.update()
                        else:
                            _loss.backward()
                            torch.nn.utils.clip_grad_norm_(_model.parameters(), 1.0)
                            _opt.step()
                        _sched.step()
                        _tr_loss += float(_loss.item())

                    _model.eval()
                    _va_loss = 0.0
                    _all_p, _all_y = [], []
                    with torch.no_grad():
                        for _x, _yb, _ye in _val_loader:
                            _x, _yb, _ye = _x.to(_device), _yb.to(_device), _ye.to(_device)
                            with torch.amp.autocast(device_type=_device.type, dtype=_amp_dtype, enabled=(_amp_dtype is not None)):
                                _out = _model(_x)
                                _loss = _criterion(_out["bust"], _out["error"], _yb, _ye)
                            _va_loss += float(_loss.item())
                            _all_p.append(_out["bust"].float().cpu().numpy())
                            _all_y.append(_yb.float().cpu().numpy())

                    _tr_avg = _tr_loss / max(1, len(_train_loader))
                    _va_avg = _va_loss / max(1, len(_val_loader))
                    _p_cat = np.concatenate(_all_p, axis=0)
                    _y_cat = np.concatenate(_all_y, axis=0)

                    # Mean PR-AUC across 4 target variables
                    _pr_list = []
                    _br_list = []
                    for _vi in range(len(VAR_CODES)):
                        _yt = _y_cat[:, :, _vi].ravel()
                        _yp = _p_cat[:, :, _vi].ravel()
                        if _yt.sum() > 0 and _yt.sum() < _yt.size:
                            _pr_list.append(float(average_precision_score(_yt, _yp)))
                        _br_list.append(float(brier_score_loss(_yt, _yp)))

                    _mean_pr = float(np.mean(_pr_list)) if _pr_list else 0.0
                    _mean_br = float(np.mean(_br_list))

                    if _va_avg < _best_val_loss:
                        _best_val_loss = _va_avg
                        # Save bare state_dict matching InferenceRunner.load()
                        torch.save(_model.state_dict(), _best_ckpt)

                    _history.append(
                        {
                            "epoch": _ep,
                            "train_loss": round(_tr_avg, 4),
                            "val_loss": round(_va_avg, 4),
                            "val_pr_auc": round(_mean_pr, 4),
                            "val_brier": round(_mean_br, 4),
                        }
                    )
                    _pbar.update(increment=1, subtitle=f"Ep {_ep}/{_epochs} | Val Loss {_va_avg:.4f} | PR-AUC {_mean_pr:.4f}")

            _elapsed = time.perf_counter() - _t0
            train_report = {
                "best_ckpt": str(_best_ckpt),
                "best_val_loss": _best_val_loss,
                "elapsed_sec": _elapsed,
                "amp_dtype": str(_amp_dtype),
                "history": _history,
            }
            (_weights_dir / "train_history.json").write_text(json.dumps(train_report, indent=2), encoding="utf-8")

            _train_view = mo.vstack(
                [
                    mo.md(
                        f"### Training Complete in `{_elapsed:.1f}s` (`{_amp_dtype}`)\nBest Val Loss: `{_best_val_loss:.4f}` | Saved checkpoint: `{_best_ckpt}`"
                    ),
                    mo.ui.table(_history),
                ]
            )
    else:
        _ckpt = Path(work_dir_ui.value) / "weights" / "bustnet_real_best.pt"
        if _ckpt.exists():
            _train_view = mo.callout(
                mo.md(f"Found trained checkpoint `{_ckpt}`. Ready for Step 3 calibration & held-out evaluation."),
                kind="info",
            )
        else:
            _train_view = mo.callout(
                mo.md("Click **2. Train BustNet on GPU** after staging real data."),
                kind="neutral",
            )
    _train_view
    return (train_report,)


@app.cell
def _(
    BustNet,
    C,
    LogisticRegression,
    NORM_MU,
    NORM_SIGMA,
    Path,
    T,
    V,
    VAR_CODES,
    average_precision_score,
    brier_score_loss,
    btn_eval,
    build_split_calendar,
    corpus_mode_ui,
    json,
    mo,
    np,
    roc_auc_score,
    staging_summary,
    torch,
    work_dir_ui,
):
    eval_report = None
    if btn_eval.value:
        _weights_dir = Path(work_dir_ui.value) / "weights"
        _ckpt_path = _weights_dir / "bustnet_real_best.pt"
        if not _ckpt_path.exists() or not staging_summary:
            _eval_view = mo.callout(mo.md("Need staged data (Step 1) and trained checkpoint (Step 2) first."), kind="warn")
        else:
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _model = BustNet().to(_device)
            _model.load_state_dict(torch.load(_ckpt_path, map_location=_device, weights_only=True))
            _model.eval()

            _mu = NORM_MU.reshape(1, C, 1, 1)
            _sigma = NORM_SIGMA.reshape(1, C, 1, 1)

            def _run_split(dirs):
                probs_l, yb_l, ye_l, spr_l, dates_l = [], [], [], [], []
                for d_str in dirs:
                    d = Path(d_str)
                    x = np.load(d / "X.npy").astype(np.float32)
                    yb = np.load(d / "Yb_true.npy").astype(np.float32)
                    ye = np.load(d / "Ye_true.npy").astype(np.float32)
                    x[:, 1] = np.log1p(np.maximum(x[:, 1], 0.0))
                    x = (x - _mu) / _sigma
                    with torch.no_grad():
                        xt = torch.from_numpy(x).unsqueeze(0).to(_device)
                        out = _model(xt)
                        pb = out["bust"].squeeze(0).float().cpu().numpy()
                    probs_l.append(pb)
                    yb_l.append(yb)
                    ye_l.append(ye)
                    dates_l.append(d.name.replace("real_", ""))
                    spr_path = d / "gefs_spread.npy"
                    spr_l.append(np.load(spr_path).astype(np.float32) if spr_path.exists() else None)
                return np.stack(probs_l), np.stack(yb_l), np.stack(ye_l), spr_l, dates_l

            _val_dirs = staging_summary["splits"]["val"] or staging_summary["splits"]["train"][-2:]
            _test_dirs = staging_summary["splits"]["test"] or _val_dirs

            _vp, _vyb, _, _vspr, _ = _run_split(_val_dirs)
            _tp, _tyb, _tye, _tspr, _tdates = _run_split(_test_dirs)

            # 1. Fit per-variable Temperature Scaling on 2022 Validation Set
            _temps = {}
            for _vi, _vname in enumerate(VAR_CODES):
                _p_v = np.clip(_vp[:, :, _vi].ravel(), 1e-6, 1.0 - 1e-6)
                _y_v = _vyb[:, :, _vi].ravel()
                _logits_v = np.log(_p_v / (1.0 - _p_v))
                # Grid search temperature T in [0.4, 3.5] minimizing Brier Score
                _best_t, _best_bs = 1.0, float("inf")
                for _cand_t in np.linspace(0.4, 3.5, 63):
                    _cal_p = 1.0 / (1.0 + np.exp(-_logits_v / _cand_t))
                    _bs = float(np.mean((_cal_p - _y_v) ** 2))
                    if _bs < _best_bs:
                        _best_bs = _bs
                        _best_t = float(_cand_t)
                _temps[_vname] = round(_best_t, 4)

            # Apply calibrated temperatures to 2023 test logits
            _tp_cal = np.empty_like(_tp)
            for _vi, _vname in enumerate(VAR_CODES):
                _p_t = np.clip(_tp[:, :, _vi], 1e-6, 1.0 - 1e-6)
                _lg = np.log(_p_t / (1.0 - _p_t))
                _tp_cal[:, :, _vi] = 1.0 / (1.0 + np.exp(-_lg / _temps[_vname]))

            # 2. Compute Baselines on Held-Out 2023
            # (a) Climatology: constant base rate from training corpus
            _train_rates = staging_summary.get("base_rates", {})

            # (b) Persistence baseline: previous test cycle's observed Day-1 bust rate carried forward
            _pers_p = np.zeros_like(_tp_cal)
            for _ni in range(len(_test_dirs)):
                if _ni == 0:
                    for _vi, _vname in enumerate(VAR_CODES):
                        _pers_p[_ni, :, _vi] = float(_train_rates.get(_vname, 0.05))
                else:
                    # Day-1 realized bust from previous cycle broadcast across lead window
                    _pers_p[_ni] = np.broadcast_to(_tyb[_ni - 1, 0:1], _pers_p[_ni].shape)

            # (c) GEFS Ensemble Spread Logistic Regression (fit on 2022 val spread, eval on 2023 test)
            _gefs_p = np.full_like(_tp_cal, np.nan)
            _val_has_gefs = [i for i, s in enumerate(_vspr) if s is not None]
            _test_has_gefs = [i for i, s in enumerate(_tspr) if s is not None]
            if _val_has_gefs and _test_has_gefs:
                for _vi in range(V):
                    _vx = np.concatenate([_vspr[i][:, _vi].ravel() for i in _val_has_gefs])
                    _vy = np.concatenate([_vyb[i, :, _vi].ravel() for i in _val_has_gefs])
                    _valid_m = np.isfinite(_vx)
                    if _valid_m.sum() > 100 and _vy[_valid_m].sum() > 5:
                        _lr_gefs = LogisticRegression(max_iter=200)
                        _lr_gefs.fit(_vx[_valid_m].reshape(-1, 1)[::16], _vy[_valid_m][::16])
                        for _ti in _test_has_gefs:
                            _tx = _tspr[_ti][:, _vi]
                            _ok = np.isfinite(_tx)
                            _pred_flat = np.full(_tx.size, float(_vy.mean()), dtype=np.float32)
                            if _ok.any():
                                _pred_flat[_ok.ravel()] = _lr_gefs.predict_proba(
                                    _tx.ravel()[_ok.ravel()].reshape(-1, 1)
                                )[:, 1]
                            _gefs_p[_ti, :, _vi] = _pred_flat.reshape(T, _tx.shape[1], _tx.shape[2])

            def _score_model(y_true, y_prob):
                _m = np.isfinite(y_prob)
                if not _m.any():
                    return None
                _yt = y_true[_m]
                _yp = np.clip(y_prob[_m], 0.0, 1.0)
                _br = float(brier_score_loss(_yt, _yp))
                _base = float(_yt.mean())
                _br_clim = _base * (1.0 - _base)
                _bss = 1.0 - (_br / max(_br_clim, 1e-12))
                _pr = float(average_precision_score(_yt, _yp)) if 0 < _yt.sum() < _yt.size else 0.0
                _auc = float(roc_auc_score(_yt, _yp)) if 0 < _yt.sum() < _yt.size else 0.5
                return {
                    "base_rate": round(_base, 4),
                    "pr_auc": round(_pr, 4),
                    "auroc": round(_auc, 4),
                    "brier": round(_br, 4),
                    "bss": round(_bss, 4),
                }

            _summary_rows = []
            for _vi, _vname in enumerate(VAR_CODES):
                _clim_prob = np.full_like(_tyb[:, :, _vi], float(_train_rates.get(_vname, _vyb[:, :, _vi].mean())))
                for _mname, _preds in [
                    ("Climatology", _clim_prob),
                    ("Persistence", _pers_p[:, :, _vi]),
                    ("GEFS Spread Logistic", _gefs_p[:, :, _vi]),
                    ("BustNet (Raw)", _tp[:, :, _vi]),
                    ("BustNet (Calibrated)", _tp_cal[:, :, _vi]),
                ]:
                    _sc = _score_model(_tyb[:, :, _vi], _preds)
                    if _sc:
                        _summary_rows.append({"variable": _vname, "model": _mname, **_sc})

            # Reliability diagram bins (10 uniform bins on calibrated BustNet aggregate)
            _rel_bins = []
            _yt_all = _tyb.ravel()
            _yp_all = _tp_cal.ravel()
            for _bi in range(10):
                _lo, _hi = _bi * 0.1, (_bi + 1) * 0.1
                _mask = (_yp_all >= _lo) & (_yp_all < _hi if _bi < 9 else _yp_all <= _hi)
                if _mask.any():
                    _rel_bins.append(
                        {
                            "bin": f"{_lo:.1f}-{_hi:.1f}",
                            "count": int(_mask.sum()),
                            "mean_pred": round(float(_yp_all[_mask].mean()), 4),
                            "empirical_freq": round(float(_yt_all[_mask].mean()), 4),
                        }
                    )

            # 2023 Held-Out Cyclone & Monsoon Case Studies
            _cal_spec = build_split_calendar(corpus_mode_ui.value)
            _case_rows = []
            for _cname, (_s0, _s1) in _cal_spec.get("case_studies", {}).items():
                _s0_c, _s1_c = _s0.replace("-", ""), _s1.replace("-", "")
                _idxs = [i for i, d in enumerate(_tdates) if _s0_c <= d <= _s1_c]
                if _idxs:
                    _cp = _tp_cal[_idxs]
                    _cy = _tyb[_idxs]
                    _sc_case = _score_model(_cy, _cp)
                    _case_rows.append(
                        {
                            "event": _cname,
                            "cycles": len(_idxs),
                            "mean_pred_p_bust": round(float(_cp.mean()), 4),
                            "max_pred_p_bust": round(float(_cp.max()), 4),
                            "observed_bust_rate": round(float(_cy.mean()), 4),
                            "pr_auc": _sc_case["pr_auc"] if _sc_case else 0.0,
                            "brier": _sc_case["brier"] if _sc_case else 0.0,
                        }
                    )

            eval_report = {
                "temperatures": _temps,
                "test_cycles": len(_test_dirs),
                "gefs_covered_test_cycles": len(_test_has_gefs),
                "benchmark_table": _summary_rows,
                "reliability_bins": _rel_bins,
                "case_studies_2023": _case_rows,
            }
            (_weights_dir / "calibration.json").write_text(json.dumps({"temperatures": _temps}, indent=2), encoding="utf-8")
            (_weights_dir / "eval_2023_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

            _eval_view = mo.vstack(
                [
                    mo.md(
                        f"""
                        ### Held-Out 2023 Benchmark Complete (`{len(_test_dirs)}` test cycles, `{len(_test_has_gefs)}` with GEFS spread)
                        - **Fitted 2022 Temperatures:** `{_temps}`
                        - **Artifacts Saved:** `{_weights_dir / 'calibration.json'}` and `{_weights_dir / 'eval_2023_report.json'}`
                        """
                    ),
                    mo.md("#### 1. Model vs Baselines (PR-AUC, Brier Score, Brier Skill Score)"),
                    mo.ui.table(_summary_rows),
                    mo.md("#### 2. Calibration Reliability Bins (Calibrated BustNet on Held-Out 2023)"),
                    mo.ui.table(_rel_bins),
                    mo.md("#### 3. 2023 Indian Case Studies (Biparjoy, Mocha, Michaung, Monsoon)"),
                    mo.ui.table(_case_rows) if _case_rows else mo.md("*No matching case study dates in active test split.*"),
                ]
            )
    else:
        _rep_file = Path(work_dir_ui.value) / "weights" / "eval_2023_report.json"
        if _rep_file.exists():
            _cached = json.loads(_rep_file.read_text(encoding="utf-8"))
            _eval_view = mo.vstack(
                [
                    mo.callout(mo.md(f"Loaded previous 2023 benchmark (`{_cached['test_cycles']}` test cycles)."), kind="info"),
                    mo.ui.table(_cached["benchmark_table"]),
                ]
            )
        else:
            _eval_view = mo.callout(
                mo.md("Click **3. Calibrate (2022) & Evaluate Held-Out 2023** after training completes."),
                kind="neutral",
            )
    _eval_view
    return (eval_report,)


if __name__ == "__main__":
    app.run()
