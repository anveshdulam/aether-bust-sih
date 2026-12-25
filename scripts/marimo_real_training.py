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
    import threading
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
        threading,
        time,
        zipfile,
    )


@app.cell
def _(mo, shutil, subprocess, sys):
    # Fail loudly on missing dependencies instead of mutating the environment at runtime.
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
        ("zarr", "zarr>=2.16,<3"),
        ("fsspec", "fsspec"),
        ("aiohttp", "aiohttp"),
        ("gcsfs", "gcsfs"),
    ]
    _missing = []
    for _mod, _pkg in _required:
        try:
            __import__(_mod)
        except ModuleNotFoundError:
            _missing.append(_pkg)

    if _missing:
        raise RuntimeError(
            "Missing training dependencies: "
            + ", ".join(_missing)
            + ". Install the training environment first via: "
            + "pip install -r requirements-training.txt"
        )

    import fsspec
    import numpy as np
    import requests
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import xarray as xr
    import zarr
    from scipy.interpolate import RegularGridInterpolator
    from scipy.optimize import minimize as scipy_minimize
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
        fsspec,
        nn,
        np,
        requests,
        roc_auc_score,
        scipy_minimize,
        torch,
        xr,
        zarr,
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
    epochs_ui = mo.ui.slider(start=5, stop=60, step=5, value=30, label="Training Epochs")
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
    alpha_cap_ui = mo.ui.dropdown(
        options={
            "0.96 (V3 parity)": "0.96",
            "0.992 (rare-class balanced z500)": "0.992",
        },
        value="0.96 (V3 parity)",
        label="Focal Alpha Cap (Ablation)",
    )
    z500_weight_ui = mo.ui.dropdown(
        options={
            "0.25 (V3 parity)": "0.25",
            "0.45 (z500 loss boost)": "0.45",
        },
        value="0.25 (V3 parity)",
        label="z500 Loss Weight (Ablation)",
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
            mo.hstack([alpha_cap_ui, z500_weight_ui], widths="equal"),
            cds_key_ui,
            work_dir_ui,
            mo.hstack([btn_stage_data, btn_train, btn_eval], justify="start", gap=1.0),
        ]
    )
    return (
        alpha_cap_ui,
        batch_size_ui,
        btn_eval,
        btn_stage_data,
        btn_train,
        cds_key_ui,
        corpus_mode_ui,
        epochs_ui,
        lr_ui,
        work_dir_ui,
        z500_weight_ui,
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
        def __init__(self, alpha=0.75, gamma=2.0, lam_hit=1.0, lam_all=0.1, beta_cls=1.0, beta_reg=0.5, var_weights=None):
            super().__init__()
            if isinstance(alpha, (list, tuple)):
                self.register_buffer("alpha_vec", torch.tensor(alpha, dtype=torch.float32))
            else:
                self.register_buffer("alpha_vec", torch.full((V,), float(alpha), dtype=torch.float32))
            self.gamma = gamma
            self.lam_hit = lam_hit
            self.lam_all = lam_all
            self.beta_cls = beta_cls
            self.beta_reg = beta_reg
            if var_weights is not None:
                self.w_v = torch.tensor(var_weights, dtype=torch.float32)
            else:
                self.w_v = torch.tensor([W_CONF[v] for v in VAR_CODES], dtype=torch.float32)
            self.tau = torch.tensor([TAU[v] for v in VAR_CODES], dtype=torch.float32)

        def forward(self, yb_pred, ye_pred, yb_true, ye_true):
            dev = yb_pred.device
            w_v = self.w_v.to(dev).view(1, 1, V, 1, 1)
            tau = self.tau.to(dev).view(1, 1, V, 1, 1)
            alpha_pos = self.alpha_vec.to(dev).view(1, 1, V, 1, 1)

            yb_c = yb_pred.float().clamp(1e-6, 1.0 - 1e-6)
            bce = F.binary_cross_entropy(yb_c, yb_true.float(), reduction="none")
            p_t = torch.where(yb_true == 1, yb_c, 1.0 - yb_c)
            alpha_t = torch.where(yb_true == 1, alpha_pos, 1.0 - alpha_pos)
            l_cls_v = (alpha_t * torch.pow(1.0 - p_t, self.gamma) * bce).mean(dim=(0, 1, 3, 4))

            mae = torch.abs(ye_pred.float() / tau - ye_true.float() / tau)
            hit_mask = (yb_true == 1).float()
            mae_hit = (mae * hit_mask).sum(dim=(0, 1, 3, 4)) / hit_mask.sum(dim=(0, 1, 3, 4)).clamp(min=1.0)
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
        """Returns strict 4-way temporally purged splits: train, val, calibration, test."""
        if scope == "smoke":
            return {
                "train": _range_dates("2023-01-01", "2023-01-02"),
                "val": _range_dates("2023-01-13", "2023-01-13"),
                "calibration": _range_dates("2023-01-24", "2023-01-24"),
                "test": _range_dates("2023-02-04", "2023-02-05"),
                "case_studies": {"Feb2023_Sample": ("2023-02-04", "2023-02-05")},
            }

        if scope == "full":
            # Strict 4-way temporal splits with >= 14 day purge gaps between every adjacent window.
            return {
                "train": _range_dates("2021-04-01", "2022-07-31"),
                "val": _range_dates("2022-08-15", "2022-10-31"),
                "calibration": _range_dates("2022-11-15", "2022-12-20"),
                "test": _range_dates("2023-01-15", "2023-12-20"),
                "case_studies": {
                    "Cyclone_Mocha_2023": ("2023-05-05", "2023-05-15"),
                    "Cyclone_Biparjoy_2023": ("2023-06-05", "2023-06-16"),
                    "Monsoon_Peak_Jul2023": ("2023-07-05", "2023-07-25"),
                    "Cyclone_Michaung_2023": ("2023-11-28", "2023-12-06"),
                },
            }

        # Default V3: Full-Season Extreme Corpus with explicit 4-way split + >= 15d purge gaps
        train_dates = (
            _range_dates("2021-04-10", "2021-04-20")   # Pre-Monsoon WD & Heatwave
            + _range_dates("2021-05-12", "2021-05-28") # Cyclones Tauktae + Yaas
            + _range_dates("2021-06-20", "2021-08-31") # Peak Monsoon 2021
            + _range_dates("2021-09-22", "2021-10-05") # Cyclones Gulab + Shaheen
            + _range_dates("2021-12-01", "2021-12-10") # Cyclone Jawad / Winter trough
            + _range_dates("2022-01-05", "2022-02-20") # Winter Western Disturbances (z500 troughs)
            + _range_dates("2022-05-04", "2022-05-14") # Cyclone Asani
            + _range_dates("2022-06-15", "2022-07-31") # Peak Monsoon 2022
        )
        val_dates = (
            _range_dates("2022-08-15", "2022-09-10")   # Late Monsoon 2022 (15d purge after July 31)
            + _range_dates("2022-10-20", "2022-10-28") # Cyclone Sitrang
        )
        calibration_dates = (
            _range_dates("2022-11-15", "2022-12-20")   # 18d purge after Oct 28; Cyclone Mandous + Dec troughs
        )
        test_dates = (
            _range_dates("2023-01-15", "2023-01-25")   # Winter WD (26d purge after Dec 20)
            + _range_dates("2023-05-05", "2023-05-15") # Cyclone Mocha
            + _range_dates("2023-06-05", "2023-06-16") # Cyclone Biparjoy
            + _range_dates("2023-07-05", "2023-07-25") # Monsoon North-India floods
            + _range_dates("2023-11-28", "2023-12-06") # Cyclone Michaung
        )
        return {
            "train": train_dates,
            "val": val_dates,
            "calibration": calibration_dates,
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
    fsspec,
    json,
    np,
    os,
    requests,
    tarfile,
    threading,
    xr,
    zarr,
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

    def _gefs_spread_patterns_for_lead(lead_day: int):
        fhr = lead_day * 24
        # Verified on NOAA S3: GEFS gespr carries 6h APCP spread, not 24h cumulative spread.
        return [
            (f":TMP:2 m above ground:{fhr} hour fcst:ens std dev", "t2m"),
            (f":APCP:surface:{fhr - 6}-{fhr} hour acc fcst:ens std dev", "tp_6h_spread"),
            (f":HGT:500 mb:{fhr} hour fcst:ens std dev", "z500"),
            (f":UGRD:850 mb:{fhr} hour fcst:ens std dev", "u850"),
            (f":VGRD:850 mb:{fhr} hour fcst:ens std dev", "v850"),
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
        """Regrid any [lat, lon] field onto exact [128, 128] south-up LAT_GRID x LON_GRID without silent extrapolation."""
        arr = np.asarray(field_2d, dtype=np.float32)
        la = np.asarray(lats, dtype=np.float64)
        lo = np.asarray(lons, dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (la.size, lo.size):
            raise ValueError(f"Field shape {arr.shape} mismatches coords ({la.size}, {lo.size})")
        if lo.max() > 180.0 and LAMBDA_MIN >= 0.0:
            lo = np.where(lo > 180.0, lo - 360.0, lo)
        if la.size >= 2:
            diffs = np.diff(la)
            if np.all(diffs < 0):
                la = la[::-1]
                arr = arr[::-1, :]
            elif not np.all(diffs > 0):
                raise ValueError("Latitude coordinate vector is not strictly monotonic")
        if lo.size >= 2:
            order = np.argsort(lo, kind="mergesort")
            lo = lo[order]
            arr = arr[:, order]
            if not np.all(np.diff(lo) > 0):
                raise ValueError("Longitude coordinate vector contains duplicates")
        if la[0] > float(LAT_GRID.min()) + 1e-5 or la[-1] < float(LAT_GRID.max()) - 1e-5:
            raise ValueError(f"Latitude [{la[0]:.2f}, {la[-1]:.2f}] does not cover India domain")
        if lo[0] > float(LON_GRID.min()) + 1e-5 or lo[-1] < float(LON_GRID.max()) - 1e-5:
            raise ValueError(f"Longitude [{lo[0]:.2f}, {lo[-1]:.2f}] does not cover India domain")
        interp = RegularGridInterpolator((la, lo), arr, method="linear", bounds_error=False, fill_value=np.nan)
        yy, xx = np.meshgrid(LAT_GRID, LON_GRID, indexing="ij")
        pts = np.stack([yy.ravel(), xx.ravel()], axis=-1)
        out = interp(pts).reshape(H, W).astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError("Regridded field contains non-finite values")
        return out

    def _parse_step_range_hours(step_range) -> tuple[int, int]:
        s = str(step_range).strip()
        if "-" in s:
            a, b = s.split("-", 1)
            return int(a.strip()), int(b.strip())
        hr = int(s)
        return hr, hr

    def _convert_units(arr: np.ndarray, units: str, kind: str) -> np.ndarray:
        u = str(units or "").strip().lower().replace("**", "^")
        if kind == "pressure":
            if u in {"pa", "pascal", "pascals"}:
                return (arr / np.float32(100.0)).astype(np.float32)
            if u in {"hpa", "mb", "millibar", "hectopascal"}:
                return arr.astype(np.float32)
        elif kind == "precip":
            if u in {"kg m^-2", "kg m-2", "kg/m^2", "kg/m2", "mm"}:
                return arr.astype(np.float32)
            if u in {"m", "meter", "meters"}:
                return (arr * np.float32(1000.0)).astype(np.float32)
        elif kind == "geopotential":
            if u in {"gpm", "m"}:
                return arr.astype(np.float32)
            if u in {"m^2 s^-2", "m2 s-2", "j kg^-1", "j kg-1"}:
                return (arr / np.float32(9.80665)).astype(np.float32)
        elif kind == "temperature":
            if u in {"k", "kelvin"}:
                return arr.astype(np.float32)
            if u in {"c", "degc", "celsius"}:
                return (arr + np.float32(273.15)).astype(np.float32)
        raise ValueError(f"Unsupported {kind} unit '{units}'")

    def _deaccumulate_daily_precip(tp_cum_all: np.ndarray, tol_mm: float = 0.1, max_reset_mm: float = 1.0) -> np.ndarray:
        if not np.isfinite(tp_cum_all).all():
            raise ValueError("Non-finite values in cumulative GFS precipitation")
        if float(tp_cum_all[0].min()) < -max_reset_mm:
            raise ValueError(f"Negative Day 1 cumulative precip: {float(tp_cum_all[0].min()):.3f} mm")
        daily = np.empty_like(tp_cum_all, dtype=np.float32)
        daily[0] = np.maximum(tp_cum_all[0], np.float32(0.0))
        for d_idx in range(1, tp_cum_all.shape[0]):
            diff = tp_cum_all[d_idx] - tp_cum_all[d_idx - 1]
            min_diff = float(diff.min())
            if min_diff < -tol_mm:
                raise ValueError(
                    f"Precipitation reset/corruption at lead day {d_idx + 1}: diff={min_diff:.3f} mm"
                )
            daily[d_idx] = np.maximum(diff, np.float32(0.0))
        return daily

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

    def _read_raw_apcp_step_ranges(grib_path: Path):
        if not grib_path.is_file():
            return []
        try:
            import eccodes
        except Exception:
            return []
        out = []
        with open(grib_path, "rb") as fh:
            while True:
                gid = eccodes.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                try:
                    sn = str(eccodes.codes_get(gid, "shortName")).lower()
                    if sn in ("tp", "apcp"):
                        out.append(str(eccodes.codes_get(gid, "stepRange")))
                finally:
                    eccodes.codes_release(gid)
        return out

    def _read_grib_vars(grib_path: Path, expected_apcp_range=None) -> tuple[dict, dict]:
        import cfgrib

        raw_apcp = _read_raw_apcp_step_ranges(grib_path) if expected_apcp_range is not None else []
        if expected_apcp_range is not None and raw_apcp:
            for rr in raw_apcp:
                if _parse_step_range_hours(rr) != expected_apcp_range:
                    raise ValueError(
                        f"APCP binary GRIB2 stepRange mismatch: expected {expected_apcp_range}, got '{rr}'"
                    )

        datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
        extracted = {}
        units_map = {}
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
                    step_range = str(da.attrs.get("GRIB_stepRange", ""))
                    u = str(da.attrs.get("units", da.attrs.get("GRIB_units", "")))
                    if "isobaricInhPa" in da.dims:
                        for lvl in np.atleast_1d(da.coords["isobaricInhPa"].values):
                            arr2d = np.squeeze(da.sel(isobaricInhPa=lvl).values)
                            if arr2d.ndim == 2:
                                key = f"{'gh' if cf in ('gh', 'z') else cf}{int(lvl)}"
                                extracted[key] = _interp_to_india_south_up(arr2d, lats, lons)
                                units_map[key] = u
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
                        if expected_apcp_range is not None:
                            if not step_range and raw_apcp:
                                step_range = raw_apcp[0]
                            if _parse_step_range_hours(step_range) != expected_apcp_range:
                                raise ValueError(
                                    f"APCP stepRange mismatch: expected {expected_apcp_range}, got '{step_range}'"
                                )
                    extracted[key] = _interp_to_india_south_up(arr, lats, lons)
                    units_map[key] = u
        finally:
            for ds in datasets:
                ds.close()
        return extracted, units_map

    def _fetch_gfs_cycle(init_date, tmp_dir: Path):
        """Download & validate 10-day GFS 12Z forecast into [10, 10, 128, 128] south-up physical units."""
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
                vmap, umap = _read_grib_vars(grib_f, expected_apcp_range=(0, fhr))
                t2m_key = "2t" if "2t" in vmap else "t2m"
                prmsl_key = "prmsl" if "prmsl" in vmap else "msl"
                z500_key = "gh500" if "gh500" in vmap else "gh"
                req = (t2m_key, "tp", z500_key, "u850", "v850", "cape", prmsl_key, "u250", "v250")
                if any(k not in vmap for k in req):
                    return lead_idx, None

                t2m = _convert_units(vmap[t2m_key], umap[t2m_key], "temperature")
                tp_cum = _convert_units(vmap["tp"], umap["tp"], "precip")
                z500 = _convert_units(vmap[z500_key], umap[z500_key], "geopotential")
                u850, v850 = vmap["u850"], vmap["v850"]
                cape = np.maximum(vmap["cape"], 0.0)
                mslp = _convert_units(vmap[prmsl_key], umap[prmsl_key], "pressure")
                u250, v250 = vmap["u250"], vmap["v250"]
                ws850 = np.sqrt(u850**2 + v850**2)
                z500_anom = z500 - 5820.0
                shear = np.sqrt((u250 - u850) ** 2 + (v250 - v850) ** 2)
                stack = np.stack(
                    [t2m, tp_cum, z500, u850, v850, ws850, cape, mslp, z500_anom, shear], axis=0
                ).astype(np.float32)
                if not np.isfinite(stack).all():
                    raise ValueError(f"Non-finite values in GFS {dstr} f{fhr:03d}")
                return lead_idx, stack
            finally:
                grib_f.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=10) as ex:
            results = list(ex.map(_one_lead, range(T)))

        for lead_idx, stack in results:
            if stack is None:
                return None
            X_phys[lead_idx] = stack

        X_phys[:, 1] = _deaccumulate_daily_precip(X_phys[:, 1])
        return X_phys

    def _fetch_gefs_spread_cycle(init_date, tmp_dir: Path):
        """Download GEFS ensemble spread (gespr) for [10, 4, 128, 128] matching VAR_CODES (NaN when unavailable)."""
        dstr = init_date.strftime("%Y%m%d")
        spr_cube = np.full((T, V, H, W), np.nan, dtype=np.float32)

        def _one_lead(lead_idx):
            lead_day = lead_idx + 1
            fhr = lead_day * 24
            urls = [
                f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{dstr}/12/atmos/pgrb2ap5/gespr.t12z.pgrb2a.0p50.f{fhr:03d}",
                f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{dstr}/12/pgrb2ap5/gespr.t12z.pgrb2a.0p50.f{fhr:03d}",
            ]
            grib_f = tmp_dir / f"gefs_spr_{dstr}_f{fhr:03d}.grib2"
            try:
                ok = False
                for u in urls:
                    if _fetch_idx_grib_subset(u, _gefs_spread_patterns_for_lead(lead_day), grib_f):
                        ok = True
                        break
                if not ok:
                    return lead_idx, None
                vmap, _ = _read_grib_vars(grib_f, expected_apcp_range=(fhr - 6, fhr))
                t2m_s = vmap.get("2t", vmap.get("t2m"))
                tp_s = vmap.get("tp")
                z500_s = vmap.get("gh500", vmap.get("gh"))
                u850_s = vmap.get("u850")
                v850_s = vmap.get("v850")
                if t2m_s is None and z500_s is None and tp_s is None and (u850_s is None or v850_s is None):
                    return lead_idx, None
                out = np.full((V, H, W), np.nan, dtype=np.float32)
                if t2m_s is not None:
                    out[0] = t2m_s
                if tp_s is not None:
                    # Explicit 6-hour GEFS APCP spread (NOT 24h accumulation spread)
                    out[1] = tp_s
                if z500_s is not None:
                    out[2] = z500_s
                if u850_s is not None and v850_s is not None:
                    out[3] = np.sqrt(u850_s**2 + v850_s**2)
                return lead_idx, out
            finally:
                grib_f.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=10) as ex:
            results = list(ex.map(_one_lead, range(T)))

        valid_any = False
        for lead_idx, arr in results:
            if arr is not None:
                spr_cube[lead_idx] = arr
                valid_any = True
        return spr_cube if valid_any else None

    def _open_arco_era5():
        """Open Google Cloud public ARCO-ERA5 0.25deg hourly Zarr directly (no xarray zarr_format bug)."""
        gcs_url = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
        http_url = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
        for url, kw in [(gcs_url, {"token": "anon"}), (http_url, {})]:
            try:
                mapper = fsspec.get_mapper(url, **kw)
                try:
                    return zarr.open_consolidated(mapper)
                except Exception:
                    return zarr.open_group(mapper, mode="r")
            except Exception:
                continue
        raise RuntimeError("Failed to open ARCO-ERA5 Zarr over GCS and HTTPS.")

    def _build_era5_daily_cache(all_dates, era5_cache_dir: Path, progress_cb=None):
        """
        Fetch each unique valid calendar date once from ARCO-ERA5 and save India [4, 128, 128]
        (t2m [K], tp_24h [mm], z500 [gpm], ws850 [m/s]) to disk cache.
        """
        era5_cache_dir.mkdir(parents=True, exist_ok=True)
        unique_valid_dates = sorted(
            {d + datetime.timedelta(days=lead) for d in all_dates for lead in range(1, T + 1)}
        )
        missing_dates = [
            vd for vd in unique_valid_dates if not (era5_cache_dir / f"era5_{vd.strftime('%Y%m%d')}.npy").exists()
        ]
        if not missing_dates:
            return

        print(f"[ARCO-ERA5] Streaming {len(missing_dates)} unique valid days from Google Cloud (0s queue)...")
        zg = _open_arco_era5()
        raw_times = np.asarray(zg["time"][:], dtype=np.int64)
        # Filter valid hourly timestamps (hours since 1900-01-01, 1940..2030)
        valid_mask = (raw_times >= 350000) & (raw_times <= 1300000)
        valid_indices = np.flatnonzero(valid_mask)
        valid_hours = raw_times[valid_mask]

        lats_full = np.asarray(zg["latitude"][:], dtype=np.float64)
        lons_full = np.asarray(zg["longitude"][:], dtype=np.float64)
        lat_idx = np.flatnonzero((lats_full >= 5.5) & (lats_full <= 38.0))
        lon_norm = np.where(lons_full > 180.0, lons_full - 360.0, lons_full)
        lon_idx = np.flatnonzero((lon_norm >= 67.5) & (lon_norm <= 100.5))

        lat_slice = slice(int(lat_idx.min()), int(lat_idx.max()) + 1)
        lon_slice = slice(int(lon_idx.min()), int(lon_idx.max()) + 1)
        lats_sub = lats_full[lat_slice]
        lons_sub = lons_full[lon_slice]

        levels = np.asarray(zg["level"][:], dtype=np.int64)
        lvl_500 = int(np.flatnonzero(levels == 500)[0])
        lvl_850 = int(np.flatnonzero(levels == 850)[0])

        _epoch_1900 = datetime.datetime(1900, 1, 1, 0, 0)

        def _t_idx(dt_obj):
            target_hr = int((dt_obj - _epoch_1900).total_seconds() // 3600)
            pos = int(np.searchsorted(valid_hours, target_hr))
            if pos >= len(valid_hours) or valid_hours[pos] != target_hr:
                raise KeyError(f"Timestamp {dt_obj.isoformat()} ({target_hr}h) not found in ARCO-ERA5")
            return int(valid_indices[pos])

        _tls = threading.local()

        def _worker_zg():
            if not hasattr(_tls, "zg"):
                _tls.zg = _open_arco_era5()
            return _tls.zg

        def _fetch_one_day(vd):
            out_f = era5_cache_dir / f"era5_{vd.strftime('%Y%m%d')}.npy"
            if out_f.exists():
                return
            wzg = _worker_zg()
            dt_12z = datetime.datetime(vd.year, vd.month, vd.day, 12, 0)
            ti_12z = _t_idx(dt_12z)
            ti_start = _t_idx(dt_12z - datetime.timedelta(hours=23))

            t2m_raw = wzg["2m_temperature"][ti_12z, lat_slice, lon_slice]
            t2m = _interp_to_india_south_up(t2m_raw, lats_sub, lons_sub)

            if ti_12z - ti_start == 23:
                tp_24_raw = np.asarray(
                    wzg["total_precipitation"][ti_start : ti_12z + 1, lat_slice, lon_slice],
                    dtype=np.float32,
                )
            else:
                tp_24_raw = np.stack(
                    [
                        np.asarray(
                            wzg["total_precipitation"][_t_idx(dt_12z - datetime.timedelta(hours=hb)), lat_slice, lon_slice],
                            dtype=np.float32,
                        )
                        for hb in range(23, -1, -1)
                    ],
                    axis=0,
                )
            if tp_24_raw.shape[0] != 24 or not np.isfinite(tp_24_raw).all():
                raise ValueError(f"ERA5 24h precip incomplete/non-finite for {vd.isoformat()}")
            tp_24_mm = tp_24_raw * np.float32(1000.0)
            if float(tp_24_mm.min()) < -0.1:
                raise ValueError(f"ERA5 negative precip {float(tp_24_mm.min()):.3f} mm on {vd.isoformat()}")
            tp_sum = np.sum(np.maximum(tp_24_mm, np.float32(0.0)), axis=0, dtype=np.float32)
            tp_mm = _interp_to_india_south_up(tp_sum, lats_sub, lons_sub)

            z500_raw = np.asarray(wzg["geopotential"][ti_12z, lvl_500, lat_slice, lon_slice], dtype=np.float32) / 9.80665
            u850_raw = np.asarray(wzg["u_component_of_wind"][ti_12z, lvl_850, lat_slice, lon_slice], dtype=np.float32)
            v850_raw = np.asarray(wzg["v_component_of_wind"][ti_12z, lvl_850, lat_slice, lon_slice], dtype=np.float32)

            z500 = _interp_to_india_south_up(z500_raw, lats_sub, lons_sub)
            u850 = _interp_to_india_south_up(u850_raw, lats_sub, lons_sub)
            v850 = _interp_to_india_south_up(v850_raw, lats_sub, lons_sub)
            ws850 = np.sqrt(u850**2 + v850**2)

            truth_day = np.stack([t2m, tp_mm, z500, ws850], axis=0).astype(np.float32)
            np.save(out_f, truth_day)

        with ThreadPoolExecutor(max_workers=8) as ex:
            for idx_d, _ in enumerate(ex.map(_fetch_one_day, missing_dates), start=1):
                if idx_d % 10 == 0 or idx_d == len(missing_dates):
                    print(f"[ARCO-ERA5] Cached {idx_d}/{len(missing_dates)} unique valid days")

    def _extract_era5_truth(init_date, era5_cache_dir: Path) -> np.ndarray:
        """Assemble cached [10, 4, 128, 128] ERA5 ground truth for forecast cycle."""
        days = []
        for lead_idx in range(T):
            vdate = init_date + datetime.timedelta(days=lead_idx + 1)
            f = era5_cache_dir / f"era5_{vdate.strftime('%Y%m%d')}.npy"
            days.append(np.load(f).astype(np.float32))
        return np.stack(days, axis=0)

    def stage_real_corpus(split_cal: dict, work_dir: Path, cds_key: str, progress_cb=None) -> dict:
        """Downloads, validates, and atomically writes real 4-way GFS + GEFS + ARCO-ERA5 tensors."""
        import hashlib
        import shutil as _shutil
        import tempfile as _tempfile

        del cds_key  # Zero-queue ARCO-ERA5 requires no Copernicus key
        PREPROC_VER = "v3.0"
        FEAT_VER = "c10_v1"
        TGT_VER = "v4_gfs_era5_v1"
        SPLITS = ("train", "val", "calibration", "test")

        # Validate non-empty, disjoint, >= 10d temporally purged splits before downloading anything.
        for _s in SPLITS:
            if not split_cal.get(_s):
                raise RuntimeError(f"Required split '{_s}' is empty; silent substitution is forbidden.")
        _ordered = sorted(
            [(min(split_cal[s]), max(split_cal[s]), s) for s in SPLITS], key=lambda it: it[0]
        )
        for _i in range(len(_ordered) - 1):
            _gap = (_ordered[_i + 1][0] - _ordered[_i][1]).days
            if _gap <= T:
                raise RuntimeError(
                    f"Temporal purge gap violation {_ordered[_i][2]} -> {_ordered[_i + 1][2]}: {_gap}d <= {T}d"
                )

        def _sha256(p: Path) -> str:
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            return h.hexdigest()

        def _cache_valid(cdir: Path) -> bool:
            mf = cdir / "cycle_manifest.json"
            if not mf.is_file():
                return False
            try:
                meta = json.loads(mf.read_text(encoding="utf-8"))
                if (
                    meta.get("preprocessing_version") != PREPROC_VER
                    or meta.get("feature_schema_version") != FEAT_VER
                    or meta.get("target_schema_version") != TGT_VER
                ):
                    return False
                req_shapes = {
                    "X.npy": (T, C, H, W),
                    "Yb_true.npy": (T, V, H, W),
                    "Ye_true.npy": (T, V, H, W),
                    "Y_truth.npy": (T, V, H, W),
                }
                for fn, shp in req_shapes.items():
                    fp = cdir / fn
                    if not fp.is_file():
                        return False
                    arr = np.load(fp)
                    if arr.dtype != np.float32 or tuple(arr.shape) != shp or not np.isfinite(arr).all():
                        return False
                    if meta.get("files", {}).get(fn, {}).get("sha256") != _sha256(fp):
                        return False
                return True
            except Exception:
                return False

        era5_cache_dir = work_dir / "era5_daily_cache"
        tmp_dir = work_dir / "tmp_grib"
        proc_dir = work_dir / "processed_corpus"
        proc_dir.mkdir(parents=True, exist_ok=True)

        all_dates = [d for s in SPLITS for d in split_cal[s]]
        _build_era5_daily_cache(all_dates, era5_cache_dir)

        manifest = {
            "preprocessing_version": PREPROC_VER,
            "feature_schema_version": FEAT_VER,
            "target_schema_version": TGT_VER,
            "cycle_hour": 12,
            "splits": {s: [] for s in SPLITS},
            "failed": [],
            "split_base_rates": {},
        }
        tau_vec = np.array([TAU[v] for v in VAR_CODES], dtype=np.float32).reshape(1, V, 1, 1)

        total = len(all_dates)
        done = 0

        for split_name in SPLITS:
            split_dir = proc_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            pos_counts = np.zeros(V, dtype=np.float64)
            tot_counts = 0

            for init_d in split_cal[split_name]:
                dstr = init_d.strftime("%Y%m%d")
                cdir = split_dir / f"real_{dstr}"

                if _cache_valid(cdir):
                    yb_loaded = np.load(cdir / "Yb_true.npy")
                    pos_counts += yb_loaded.sum(axis=(0, 2, 3))
                    tot_counts += yb_loaded.shape[0] * yb_loaded.shape[2] * yb_loaded.shape[3]
                    manifest["splits"][split_name].append(str(cdir))
                    done += 1
                    if progress_cb:
                        progress_cb(done, total, f"{split_name}/{dstr} (validated cache)")
                    continue

                try:
                    X_phys = _fetch_gfs_cycle(init_d, tmp_dir)
                    if X_phys is None:
                        manifest["failed"].append(f"{dstr}: GFS missing or incomplete")
                        done += 1
                        continue
                    Y_truth = _extract_era5_truth(init_d, era5_cache_dir)
                    F_targets = X_phys[:, [0, 1, 2, 5], :, :]
                    Ye = np.abs(F_targets - Y_truth).astype(np.float32)
                    Yb = (Ye > tau_vec).astype(np.float32)

                    arrays_to_save = {
                        "X.npy": X_phys,
                        "Yb_true.npy": Yb,
                        "Ye_true.npy": Ye,
                        "Y_truth.npy": Y_truth,
                    }
                    if split_name in ("val", "calibration", "test"):
                        gefs_spr = _fetch_gefs_spread_cycle(init_d, tmp_dir)
                        if gefs_spr is not None:
                            arrays_to_save["gefs_spread.npy"] = gefs_spr

                    stage_tmp = Path(_tempfile.mkdtemp(prefix=f".tmp_{dstr}_", dir=str(split_dir)))
                    try:
                        files_meta = {}
                        for fn, arr in arrays_to_save.items():
                            a32 = np.asarray(arr, dtype=np.float32)
                            fp = stage_tmp / fn
                            np.save(fp, a32)
                            files_meta[fn] = {
                                "shape": list(a32.shape),
                                "dtype": str(a32.dtype),
                                "sha256": _sha256(fp),
                                "finite_fraction": float(np.isfinite(a32).mean()),
                            }
                        c_manifest = {
                            "cycle_id": f"real_{dstr}",
                            "source": "NOAA_GFS_12Z_ARCO_ERA5",
                            "init_time_utc": f"{init_d.isoformat()}T12:00:00Z",
                            "valid_dates_utc": [
                                (init_d + datetime.timedelta(days=k)).isoformat() for k in range(1, T + 1)
                            ],
                            "split": split_name,
                            "preprocessing_version": PREPROC_VER,
                            "feature_schema_version": FEAT_VER,
                            "target_schema_version": TGT_VER,
                            "files": files_meta,
                            "validation_status": "VALIDATED",
                        }
                        (stage_tmp / "cycle_manifest.json").write_text(
                            json.dumps(c_manifest, indent=2), encoding="utf-8"
                        )
                        if cdir.exists():
                            _shutil.rmtree(cdir)
                        os.replace(stage_tmp, cdir)
                    except Exception:
                        _shutil.rmtree(stage_tmp, ignore_errors=True)
                        raise

                    pos_counts += Yb.sum(axis=(0, 2, 3))
                    tot_counts += Yb.shape[0] * Yb.shape[2] * Yb.shape[3]
                    manifest["splits"][split_name].append(str(cdir))
                except Exception as exc:
                    manifest["failed"].append(f"{dstr}: {exc}")

                done += 1
                if progress_cb:
                    progress_cb(done, total, f"{split_name}/{dstr}")

            if tot_counts > 0:
                manifest["split_base_rates"][split_name] = {
                    VAR_CODES[i]: float(pos_counts[i] / tot_counts) for i in range(V)
                }

        for _s in SPLITS:
            if not manifest["splits"][_s]:
                raise RuntimeError(f"Staging produced zero valid cycles for required split '{_s}'.")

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
        _total_cycles = sum(len(_cal[_s]) for _s in ("train", "val", "calibration", "test"))
        with mo.status.progress_bar(total=_total_cycles, title="Staging Real GFS + GEFS + ERA5") as _bar:
            def _cb(_done, _tot, _msg):
                _bar.update(increment=1, subtitle=_msg)

            staging_summary = stage_real_corpus(
                _cal,
                Path(work_dir_ui.value),
                cds_key_ui.value,
                progress_cb=_cb,
            )
            staging_summary["corpus_mode"] = corpus_mode_ui.value
            import json as _jm
            _mf_out = Path(work_dir_ui.value) / "processed_corpus" / "manifest.json"
            _mf_out.write_text(_jm.dumps(staging_summary, indent=2), encoding="utf-8")
        _counts = {k: len(v) for k, v in staging_summary["splits"].items()}
        _out = mo.md(
            f"""
            ### Dataset Staging Complete (4-Way Split, Zero Leakage)
            - **Ready Cycles:** Train `{_counts['train']}` | Val `{_counts['val']}` | Calibration `{_counts['calibration']}` | Held-Out Test `{_counts['test']}`
            - **Failed / Unavailable:** `{len(staging_summary['failed'])}`
            - **Train-Only Base Rates:** `{staging_summary['split_base_rates']['train']}`
            """
        )
    else:
        _manifest_file = Path(work_dir_ui.value) / "processed_corpus" / "manifest.json"
        if _manifest_file.exists():
            import json as _json
            staging_summary = _json.loads(_manifest_file.read_text(encoding="utf-8"))
            _counts = {k: len(v) for k, v in staging_summary["splits"].items()}
            _br = staging_summary.get("split_base_rates", {}).get("train", {})
            _out = mo.callout(
                mo.md(
                    f"Loaded cached corpus manifest: Train `{_counts.get('train', 0)}` | Val `{_counts.get('val', 0)}` | Calibration `{_counts.get('calibration', 0)}` | Test `{_counts.get('test', 0)}` | Train Base Rates `{_br}`"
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
    W_CONF,
    alpha_cap_ui,
    average_precision_score,
    batch_size_ui,
    brier_score_loss,
    btn_train,
    corpus_mode_ui,
    epochs_ui,
    json,
    lr_ui,
    mo,
    np,
    staging_summary,
    time,
    torch,
    work_dir_ui,
    z500_weight_ui,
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

            _train_dirs = staging_summary["splits"].get("train") or []
            _val_dirs = staging_summary["splits"].get("val") or []
            if not _train_dirs or not _val_dirs:
                raise RuntimeError("Missing required train or val split; silent substitution is forbidden.")
            _train_ds = _RealNpyDataset(_train_dirs)
            _val_ds = _RealNpyDataset(_val_dirs)

            _train_loader = torch.utils.data.DataLoader(
                _train_ds, batch_size=_bs, shuffle=True, num_workers=0, pin_memory=(_device.type == "cuda")
            )
            _val_loader = torch.utils.data.DataLoader(
                _val_ds, batch_size=_bs, shuffle=False, num_workers=0, pin_memory=(_device.type == "cuda")
            )

            # Strictly train-only class weights (test/val/calibration labels never used).
            _train_rates = staging_summary["split_base_rates"]["train"]
            _alpha_cap = float(alpha_cap_ui.value)
            _z500_w = float(z500_weight_ui.value)
            _alpha_vec = [
                float(np.clip(1.0 - float(_train_rates[_v]), 0.72, _alpha_cap))
                for _v in VAR_CODES
            ]
            _raw_w = [(_z500_w if _v == "z500" else float(W_CONF[_v])) for _v in VAR_CODES]
            _w_sum = sum(_raw_w)
            _var_weights = [float(x / _w_sum) for x in _raw_w]
            _model = BustNet().to(_device)
            _criterion = MultiTaskBustLoss(alpha=_alpha_vec, var_weights=_var_weights)
            _opt = torch.optim.AdamW(_model.parameters(), lr=_lr, weight_decay=1e-4)
            _sched = torch.optim.lr_scheduler.OneCycleLR(
                _opt, max_lr=_lr, total_steps=max(1, _epochs * len(_train_loader)), pct_start=0.15
            )
            _scaler = torch.amp.GradScaler("cuda", enabled=(_amp_dtype is torch.float16))

            _weights_dir = Path(work_dir_ui.value) / "weights"
            _weights_dir.mkdir(parents=True, exist_ok=True)
            _best_ckpt = _weights_dir / "bustnet_real_best.pt"

            _best_val_score = -1.0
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
                        _loss = _criterion(_out["bust"].float(), _out["error"].float(), _yb, _ye)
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
                            _loss = _criterion(_out["bust"].float(), _out["error"].float(), _yb, _ye)
                            _va_loss += float(_loss.item())
                            _all_p.append(_out["bust"].float().cpu().numpy())
                            _all_y.append(_yb.float().cpu().numpy())

                    _tr_avg = _tr_loss / max(1, len(_train_loader))
                    _va_avg = _va_loss / max(1, len(_val_loader))
                    _p_cat = np.concatenate(_all_p, axis=0)
                    _y_cat = np.concatenate(_all_y, axis=0)

                    # Macro PR-AUC across all 4 target variables (keeps rare z500 active)
                    _pr_list = []
                    _pr_by_var = {}
                    _br_list = []
                    for _vi, _vname in enumerate(VAR_CODES):
                        _yt = _y_cat[:, :, _vi].ravel()
                        _yp = _p_cat[:, :, _vi].ravel()
                        if _yt.sum() > 0 and _yt.sum() < _yt.size:
                            _v_pr = float(average_precision_score(_yt, _yp))
                            _pr_list.append(_v_pr)
                            _pr_by_var[_vname] = round(_v_pr, 4)
                        else:
                            _pr_by_var[_vname] = 0.0
                        _br_list.append(float(brier_score_loss(_yt, _yp)))

                    _mean_pr = float(np.mean(_pr_list)) if _pr_list else 0.0
                    _mean_br = float(np.mean(_br_list))

                    _best_val_loss = min(_best_val_loss, _va_avg)
                    if _mean_pr > _best_val_score:
                        _best_val_score = _mean_pr
                        # Save bare state_dict matching InferenceRunner.load()
                        torch.save(_model.state_dict(), _best_ckpt)

                    _history.append(
                        {
                            "epoch": _ep,
                            "train_loss": round(_tr_avg, 4),
                            "val_loss": round(_va_avg, 4),
                            "val_pr_auc": round(_mean_pr, 4),
                            "pr_t2m": _pr_by_var.get("t2m", 0.0),
                            "pr_tp": _pr_by_var.get("tp", 0.0),
                            "pr_z500": _pr_by_var.get("z500", 0.0),
                            "pr_ws850": _pr_by_var.get("ws850", 0.0),
                            "val_brier": round(_mean_br, 4),
                        }
                    )
                    _pbar.update(
                        increment=1,
                        subtitle=f"Ep {_ep}/{_epochs} | PR-AUC {_mean_pr:.4f} (z500 {_pr_by_var.get('z500', 0.0):.3f})",
                    )

            import hashlib as _hl
            _ckpt_sha256 = _hl.sha256(_best_ckpt.read_bytes()).hexdigest() if _best_ckpt.exists() else None
            _elapsed = time.perf_counter() - _t0
            train_report = {
                "pipeline_version": "BustNet-V3.1-Real",
                "preprocessing_version": staging_summary.get("preprocessing_version", "v3.0"),
                "feature_schema_version": staging_summary.get("feature_schema_version", "c10_v1"),
                "target_schema_version": staging_summary.get("target_schema_version", "v4_gfs_era5_v1"),
                "cycle_hour": 12,
                "corpus_mode": staging_summary.get("corpus_mode", corpus_mode_ui.value),
                "alpha_cap": _alpha_cap,
                "z500_loss_weight": _z500_w,
                "var_weights": [round(x, 4) for x in _var_weights],
                "split_counts": {k: len(v) for k, v in staging_summary["splits"].items()},
                "train_base_rates": staging_summary["split_base_rates"]["train"],
                "best_ckpt": str(_best_ckpt),
                "best_ckpt_sha256": _ckpt_sha256,
                "best_val_pr_auc": _best_val_score,
                "best_val_loss": _best_val_loss,
                "alpha_vec": _alpha_vec,
                "elapsed_sec": _elapsed,
                "amp_dtype": str(_amp_dtype),
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "history": _history,
            }
            (_weights_dir / "train_history.json").write_text(json.dumps(train_report, indent=2), encoding="utf-8")

            _train_dl = mo.download(
                data=lambda: (_weights_dir / "train_history.json").read_bytes(),
                filename="train_history.json",
                label="Download train_history.json (Full Epoch Log)",
            )
            _train_view = mo.vstack(
                [
                    mo.md(
                        f"### Training Complete in `{_elapsed:.1f}s` (`{_amp_dtype}`)\nBest Macro Val PR-AUC: `{_best_val_score:.4f}` | Best Val Loss: `{_best_val_loss:.4f}` | `alpha_v`: `{[round(x, 3) for x in _alpha_vec]}` | SHA-256: `{(_ckpt_sha256 or '')[:16]}...`"
                    ),
                    _train_dl,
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
    scipy_minimize,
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
                probs_l, errs_l, yb_l, ye_l, spr_l, dates_l = [], [], [], [], [], []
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
                        pe = out.get("error", out.get("err")).squeeze(0).float().cpu().numpy()
                    probs_l.append(pb)
                    errs_l.append(pe)
                    yb_l.append(yb)
                    ye_l.append(ye)
                    dates_l.append(d.name.replace("real_", ""))
                    spr_path = d / "gefs_spread.npy"
                    spr_l.append(np.load(spr_path).astype(np.float32) if spr_path.exists() else None)
                return np.stack(probs_l), np.stack(errs_l), np.stack(yb_l), np.stack(ye_l), spr_l, dates_l

            _cal_dirs = staging_summary["splits"].get("calibration") or []
            _test_dirs = staging_summary["splits"].get("test") or []
            if not _cal_dirs or not _test_dirs:
                raise RuntimeError("Missing required calibration or test split; silent substitution is forbidden.")

            _vp, _ve_hat, _vyb, _, _vspr, _ = _run_split(_cal_dirs)
            _tp, _te_hat, _tyb, _tye, _tspr, _tdates = _run_split(_test_dirs)

            # 1. Reproducible Stratified Per-Variable Platt Scaling (a * logit + b, a >= 0.05)
            # Fit strictly on dedicated calibration split; records convergence, bound hits & wider-bound sensitivity
            _platt_params = {}
            _platt_diag = {"sampling": "stratified_by_cycle_and_lead_day", "seed": 42, "variables": {}}
            _tp_cal = np.empty_like(_tp)
            _n_cal, _t_cal = _vp.shape[0], _vp.shape[1]
            _max_platt_samples = 200_000
            for _vi, _vname in enumerate(VAR_CODES):
                _p_v = np.clip(_vp[:, :, _vi].ravel(), 1e-6, 1.0 - 1e-6).astype(np.float64)
                _y_v = (_vyb[:, :, _vi].ravel() > 0.5).astype(np.float64)
                _logits_v = np.log(_p_v / (1.0 - _p_v))

                if 0 < _y_v.sum() < _y_v.size:
                    _rng_p = np.random.default_rng(42 + _vi)
                    _n_strata = max(_n_cal * _t_cal, 1)
                    if _y_v.size <= _max_platt_samples:
                        _idx_s = np.arange(_y_v.size, dtype=np.int64)
                    elif _y_v.size % _n_strata == 0:
                        _ps = _y_v.size // _n_strata
                        _q = max(1, _max_platt_samples // _n_strata)
                        _idx_s = np.sort(np.concatenate([
                            _rng_p.choice(np.arange(_s * _ps, (_s + 1) * _ps, dtype=np.int64), size=min(_q, _ps), replace=False)
                            for _s in range(_n_strata)
                        ]))
                    else:
                        _idx_s = np.sort(_rng_p.choice(_y_v.size, size=_max_platt_samples, replace=False))

                    _lg_sub = _logits_v[_idx_s]
                    _y_sub = _y_v[_idx_s]

                    def _platt_obj(_ab, _x=_lg_sub, _y=_y_sub):
                        _z = np.clip(_ab[0] * _x + _ab[1], -30.0, 30.0)
                        _loss = np.mean(np.logaddexp(0.0, _z) - _y * _z)
                        return _loss + 1e-3 * (_ab[0] - 1.0) ** 2

                    _res = scipy_minimize(
                        _platt_obj,
                        x0=np.array([1.0, 0.0]),
                        bounds=[(0.05, 6.0), (-12.0, 4.0)],
                        method="L-BFGS-B",
                    )
                    _res_w = scipy_minimize(
                        _platt_obj,
                        x0=np.array([1.0, 0.0]),
                        bounds=[(0.05, 10.0), (-16.0, 6.0)],
                        method="L-BFGS-B",
                    )
                    _a, _b = float(_res.x[0]), float(_res.x[1])
                    _platt_diag["variables"][_vname] = {
                        "sample_count": int(_idx_s.size),
                        "optimizer_success": bool(_res.success),
                        "optimizer_message": str(_res.message),
                        "iterations": int(_res.nit),
                        "a_hit_upper_bound": bool(_a >= 6.0 - 1e-4),
                        "a_hit_lower_bound": bool(_a <= 0.05 + 1e-4),
                        "wide_bound_sensitivity": {
                            "a": round(float(_res_w.x[0]), 4),
                            "b": round(float(_res_w.x[1]), 4),
                            "optimizer_success": bool(_res_w.success),
                        },
                    }
                else:
                    _a, _b = 1.0, 0.0
                    _platt_diag["variables"][_vname] = {"skipped": True}
                _platt_params[_vname] = {"a": round(_a, 4), "b": round(_b, 4)}

                _p_t = np.clip(_tp[:, :, _vi], 1e-6, 1.0 - 1e-6)
                _lg = np.log(_p_t / (1.0 - _p_t))
                _tp_cal[:, :, _vi] = 1.0 / (1.0 + np.exp(-(_a * _lg + _b)))

            # Calibrate validation split predictions for meta-blender & optimal threshold selection (never touches test!)
            _vp_cal = np.empty_like(_vp)
            for _vi, _vname in enumerate(VAR_CODES):
                _a_c = float(_platt_params[_vname]["a"])
                _b_c = float(_platt_params[_vname]["b"])
                _pv_c = np.clip(_vp[:, :, _vi], 1e-6, 1.0 - 1e-6)
                _lgv_c = np.log(_pv_c / (1.0 - _pv_c))
                _vp_cal[:, :, _vi] = 1.0 / (1.0 + np.exp(-(_a_c * _lgv_c + _b_c)))

            # 1b. Calibrated BustNet + GEFS Spread Meta-Blender (fit strictly on calibration split; graceful BustNet-only fallback)
            _lead_norm = np.linspace(0.1, 1.0, T, dtype=np.float64).reshape(T, 1, 1)
            _cal_has_gefs = [i for i, s in enumerate(_vspr) if s is not None]
            _test_has_gefs = [i for i, s in enumerate(_tspr) if s is not None]
            _blender_params = {}
            _tp_hybrid = _tp_cal.copy()
            for _vi, _vname in enumerate(VAR_CODES):
                if not _cal_has_gefs:
                    _blender_params[_vname] = {"enabled": False, "reason": "no_gefs_in_calibration"}
                    continue
                _lgs, _sps, _lds, _ys = [], [], [], []
                for _ci in _cal_has_gefs:
                    _g = np.asarray(_vspr[_ci][:, _vi], dtype=np.float64)
                    _p = np.clip(_vp_cal[_ci, :, _vi].astype(np.float64), 1e-6, 1.0 - 1e-6)
                    _lg_i = np.log(_p / (1.0 - _p))
                    _ld_i = np.broadcast_to(_lead_norm, _p.shape)
                    _y_i = (_vyb[_ci, :, _vi] > 0.5).astype(np.float64)
                    _ok = np.isfinite(_g) & np.isfinite(_lg_i) & np.isfinite(_y_i)
                    if _ok.any():
                        _lgs.append(_lg_i[_ok].ravel())
                        _sps.append(_g[_ok].ravel())
                        _lds.append(_ld_i[_ok].ravel())
                        _ys.append(_y_i[_ok].ravel())
                if not _ys:
                    _blender_params[_vname] = {"enabled": False, "reason": "no_finite_gefs"}
                    continue
                _x_lg, _x_sp, _x_ld, _y_bl = np.concatenate(_lgs), np.concatenate(_sps), np.concatenate(_lds), np.concatenate(_ys)
                if np.std(_x_sp) < 1e-8 or _y_bl.sum() < 10 or (_y_bl.size - _y_bl.sum()) < 10:
                    _blender_params[_vname] = {"enabled": False, "reason": "degenerate_spread_or_single_class"}
                    continue
                _rng_bl = np.random.default_rng(42 + _vi)
                if _y_bl.size > 150_000:
                    _sel = _rng_bl.choice(_y_bl.size, size=150_000, replace=False)
                    _x_lg, _x_sp, _x_ld, _y_bl = _x_lg[_sel], _x_sp[_sel], _x_ld[_sel], _y_bl[_sel]
                if _y_bl.sum() < 5 or (_y_bl.size - _y_bl.sum()) < 5:
                    _blender_params[_vname] = {"enabled": False, "reason": "insufficient_positives"}
                    continue
                _sp_mu, _sp_sd = float(np.mean(_x_sp)), float(max(np.std(_x_sp), 1e-6))
                _lr_bl = LogisticRegression(C=1.0, max_iter=300)
                _lr_bl.fit(np.column_stack([_x_lg, (_x_sp - _sp_mu) / _sp_sd, _x_ld]), _y_bl)
                _co = _lr_bl.coef_[0]
                _blender_params[_vname] = {
                    "enabled": True,
                    "w_logit_bust": round(float(_co[0]), 5),
                    "w_gefs_spread_z": round(float(_co[1]), 5),
                    "w_lead_norm": round(float(_co[2]), 5),
                    "intercept": round(float(_lr_bl.intercept_[0]), 5),
                    "spread_mean": round(_sp_mu, 6),
                    "spread_std": round(_sp_sd, 6),
                }
                for _ti in _test_has_gefs:
                    _gt = np.asarray(_tspr[_ti][:, _vi], dtype=np.float64)
                    _ok = np.isfinite(_gt)
                    if _ok.any():
                        _pt = np.clip(_tp_hybrid[_ti, :, _vi].astype(np.float64), 1e-6, 1.0 - 1e-6)
                        _lgt = np.log(_pt / (1.0 - _pt))
                        _ldt = np.broadcast_to(_lead_norm, _pt.shape)
                        _zt = np.clip(_co[0] * _lgt + _co[1] * ((_gt - _sp_mu) / _sp_sd) + _co[2] * _ldt + float(_lr_bl.intercept_[0]), -30.0, 30.0)
                        _tp_hybrid[_ti, :, _vi] = np.where(_ok, (1.0 / (1.0 + np.exp(-_zt))).astype(np.float32), _tp_hybrid[_ti, :, _vi])

            # 1c. Optimal per-variable alert thresholds (strictly on calibration split, max CSI)
            _rec_thresholds = {}
            for _vi, _vname in enumerate(VAR_CODES):
                _yt_c = (_vyb[:, :, _vi].ravel() > 0.5)
                _yp_c = np.clip(_vp_cal[:, :, _vi].ravel(), 0.0, 1.0)
                _best_csi, _best_info = -1.0, {}
                for _thr in [round(0.10 + 0.05 * _k, 2) for _k in range(14)]:
                    _pp = _yp_c >= _thr
                    _tpc, _fpc, _fnc = int((_pp & _yt_c).sum()), int((_pp & ~_yt_c).sum()), int((~_pp & _yt_c).sum())
                    _csi = float(_tpc / max(_tpc + _fpc + _fnc, 1))
                    if _csi > _best_csi:
                        _best_csi = _csi
                        _best_info = {"threshold": _thr, "csi": round(_csi, 4), "precision": round(_tpc / max(_tpc + _fpc, 1), 4), "pod_recall": round(_tpc / max(_tpc + _fnc, 1), 4)}
                _rec_thresholds[_vname] = _best_info

            # 2. Compute Baselines on Held-Out Test (Climatology strictly from train split!)
            _train_rates = staging_summary["split_base_rates"]["train"]

            # (b) Persistence baseline: previous test cycle's observed Day-1 bust rate carried forward
            _pers_p = np.zeros_like(_tp_cal)
            for _ni in range(len(_test_dirs)):
                if _ni == 0:
                    for _vi, _vname in enumerate(VAR_CODES):
                        _pers_p[_ni, :, _vi] = float(_train_rates.get(_vname, 0.05))
                else:
                    # Day-1 realized bust from previous cycle broadcast across lead window
                    _pers_p[_ni] = np.broadcast_to(_tyb[_ni - 1, 0:1], _pers_p[_ni].shape)

            # (c) GEFS Ensemble Spread Logistic Regression (fit on 2022 calibration spread, eval on 2023 test)
            _gefs_p = np.full_like(_tp_cal, np.nan)
            _val_has_gefs = _cal_has_gefs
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

            def _score_model(y_true, y_prob, ref_rate=None):
                _m = np.isfinite(y_prob)
                if not _m.any():
                    return None
                _yt = (y_true[_m] > 0.5).astype(np.float64)
                _yp = np.clip(y_prob[_m], 0.0, 1.0).astype(np.float64)
                _br = float(brier_score_loss(_yt, _yp))
                _base = float(_yt.mean())
                _ref = float(ref_rate) if ref_rate is not None else _base
                _br_ref = float(np.mean((_yt - _ref) ** 2))
                _bss = 1.0 - (_br / max(_br_ref, 1e-12))
                _br_oracle = _base * (1.0 - _base)
                _bss_oracle = 1.0 - (_br / max(_br_oracle, 1e-12))
                _pr = float(average_precision_score(_yt, _yp)) if 0 < _yt.sum() < _yt.size else 0.0
                _auc = float(roc_auc_score(_yt, _yp)) if 0 < _yt.sum() < _yt.size else 0.5
                return {
                    "base_rate": round(_base, 4),
                    "reference_rate": round(_ref, 4),
                    "reference_source": "train_climatology" if ref_rate is not None else "test_oracle",
                    "pr_auc": round(_pr, 4),
                    "auroc": round(_auc, 4),
                    "brier": round(_br, 4),
                    "bss": round(_bss, 4),
                    "bss_oracle_test": round(_bss_oracle, 4),
                }

            _summary_rows = []
            for _vi, _vname in enumerate(VAR_CODES):
                _tr_ref = float(_train_rates.get(_vname, _vyb[:, :, _vi].mean()))
                _clim_prob = np.full_like(_tyb[:, :, _vi], _tr_ref)
                for _mname, _preds in [
                    ("Climatology", _clim_prob),
                    ("Persistence", _pers_p[:, :, _vi]),
                    ("GEFS Spread Logistic", _gefs_p[:, :, _vi]),
                    ("BustNet (Raw)", _tp[:, :, _vi]),
                    ("BustNet (Calibrated)", _tp_cal[:, :, _vi]),
                    ("BustNet + GEFS Hybrid", _tp_hybrid[:, :, _vi]),
                ]:
                    _sc = _score_model(_tyb[:, :, _vi], _preds, ref_rate=_tr_ref)
                    if _sc:
                        _summary_rows.append({"variable": _vname, "model": _mname, **_sc})

            # Per-lead-day (Days 1-10) diagnostics for calibrated BustNet & Hybrid
            _by_lead = {}
            for _vi, _vname in enumerate(VAR_CODES):
                _tr_ref = float(_train_rates.get(_vname, _vyb[:, :, _vi].mean()))
                _lead_rows = []
                for _ti in range(T):
                    _sc_c = _score_model(_tyb[:, _ti, _vi], _tp_cal[:, _ti, _vi], ref_rate=_tr_ref)
                    _sc_h = _score_model(_tyb[:, _ti, _vi], _tp_hybrid[:, _ti, _vi], ref_rate=_tr_ref)
                    _d_e = (_te_hat[:, _ti, _vi] - _tye[:, _ti, _vi]).ravel().astype(np.float64)
                    _lead_rows.append({
                        "day": _ti + 1,
                        "pr_auc_cal": _sc_c["pr_auc"] if _sc_c else None,
                        "bss_cal": _sc_c["bss"] if _sc_c else None,
                        "pr_auc_hybrid": _sc_h["pr_auc"] if _sc_h else None,
                        "bss_hybrid": _sc_h["bss"] if _sc_h else None,
                        "mae": round(float(np.mean(np.abs(_d_e[np.isfinite(_d_e)]))), 4) if np.isfinite(_d_e).any() else None,
                    })
                _by_lead[_vname] = _lead_rows

            # Fast exact-sufficient-stat cycle-level 95% block bootstrap CIs (200 resamples over cycles)
            # Uses fine probability bins (incl. 500 fine bins below 0.10 for rare z500) so bootstrap takes <2s
            # instead of 1,600 x 55M-pixel sklearn sorts. Point estimates above remain exact sklearn.
            _boot_cis = {}
            _n_te = len(_test_dirs)
            if _n_te >= 4:
                _edges = np.unique(np.concatenate([
                    np.linspace(0.0, 0.10, 501),
                    np.linspace(0.10, 1.0, 901),
                ]))
                _n_bins_b = _edges.size - 1
                _rng_b = np.random.default_rng(42)
                for _vi, _vname in enumerate(VAR_CODES):
                    _tr_ref = float(_train_rates.get(_vname, _vyb[:, :, _vi].mean()))
                    for _label, _arr in (("calibrated", _tp_cal[:, :, _vi]), ("hybrid", _tp_hybrid[:, :, _vi])):
                        _pos_h = np.zeros((_n_te, _n_bins_b), dtype=np.float64)
                        _neg_h = np.zeros((_n_te, _n_bins_b), dtype=np.float64)
                        _br_s = np.zeros(_n_te, dtype=np.float64)
                        _ref_s = np.zeros(_n_te, dtype=np.float64)
                        for _ci in range(_n_te):
                            _yt_c = (_tyb[_ci, :, _vi].ravel() > 0.5)
                            _yp_c = np.clip(_arr[_ci].ravel(), 0.0, 1.0).astype(np.float64)
                            _ok_c = np.isfinite(_yp_c)
                            _yt_c, _yp_c = _yt_c[_ok_c], _yp_c[_ok_c]
                            _bi_idx = np.clip(np.searchsorted(_edges, _yp_c, side="right") - 1, 0, _n_bins_b - 1)
                            _pos_h[_ci] = np.bincount(_bi_idx[_yt_c], minlength=_n_bins_b)
                            _neg_h[_ci] = np.bincount(_bi_idx[~_yt_c], minlength=_n_bins_b)
                            _br_s[_ci] = float(np.sum((_yp_c - _yt_c.astype(np.float64)) ** 2))
                            _ref_s[_ci] = float(np.sum((_yt_c.astype(np.float64) - _tr_ref) ** 2))
                        _prs, _bss_l = [], []
                        for _ in range(200):
                            _draw = _rng_b.integers(0, _n_te, size=_n_te)
                            _cnts = np.bincount(_draw, minlength=_n_te).astype(np.float64)
                            _ph = (_cnts @ _pos_h)[::-1]
                            _nh = (_cnts @ _neg_h)[::-1]
                            _tot_p = float(_ph.sum())
                            if _tot_p <= 0.0 or float(_nh.sum()) <= 0.0:
                                continue
                            _tp_cum = np.cumsum(_ph)
                            _fp_cum = np.cumsum(_nh)
                            _rec = _tp_cum / _tot_p
                            _prec = _tp_cum / np.maximum(_tp_cum + _fp_cum, 1e-12)
                            _rec_prev = np.concatenate([[0.0], _rec[:-1]])
                            _ap = float(np.sum((_rec - _rec_prev) * _prec))
                            _ref_tot = float(np.dot(_cnts, _ref_s))
                            _bss_v = 1.0 - (float(np.dot(_cnts, _br_s)) / max(_ref_tot, 1e-12))
                            _prs.append(_ap)
                            _bss_l.append(_bss_v)
                        if _prs:
                            _boot_cis[f"{_vname}_{_label}"] = {
                                "n_cycles": _n_te,
                                "method": "sufficient_stat_histogram_cycle_bootstrap_1400_bins",
                                "pr_auc_95ci": [round(float(np.quantile(_prs, 0.025)), 4), round(float(np.quantile(_prs, 0.975)), 4)],
                                "bss_95ci": [round(float(np.quantile(_bss_l, 0.025)), 4), round(float(np.quantile(_bss_l, 0.975)), 4)],
                            }

            # Apples-to-apples 64-cycle Extreme Event Subset (when running full 340-cycle test!)
            _focused_windows = [
                ("20230115", "20230125"), ("20230505", "20230515"),
                ("20230605", "20230616"), ("20230705", "20230725"),
                ("20231128", "20231206"),
            ]
            _ev_idxs = [i for i, d in enumerate(_tdates) if any(s0 <= d <= s1 for s0, s1 in _focused_windows)]
            _focused_rows = []
            if _ev_idxs:
                for _vi, _vname in enumerate(VAR_CODES):
                    _tr_ref = float(_train_rates.get(_vname, _vyb[:, :, _vi].mean()))
                    for _mname, _preds in [
                        ("GEFS Spread Logistic", _gefs_p[_ev_idxs, :, _vi]),
                        ("BustNet (Calibrated)", _tp_cal[_ev_idxs, :, _vi]),
                        ("BustNet + GEFS Hybrid", _tp_hybrid[_ev_idxs, :, _vi]),
                    ]:
                        _sc = _score_model(_tyb[_ev_idxs, :, _vi], _preds, ref_rate=_tr_ref)
                        if _sc:
                            _focused_rows.append({"variable": _vname, "model": _mname, **_sc})

            # Per-variable & pooled reliability diagram bins + ECE
            def _rel_stats(_yt_arr, _yp_arr):
                _ytf = (_yt_arr.ravel() > 0.5).astype(np.float64)
                _ypf = np.clip(_yp_arr.ravel(), 0.0, 1.0).astype(np.float64)
                _bins = []
                _ece = 0.0
                for _bi in range(10):
                    _lo, _hi = _bi * 0.1, (_bi + 1) * 0.1
                    _mask = (_ypf >= _lo) & (_ypf < _hi if _bi < 9 else _ypf <= _hi)
                    if _mask.any():
                        _cnt = int(_mask.sum())
                        _mp = float(_ypf[_mask].mean())
                        _ef = float(_ytf[_mask].mean())
                        _ece += (_cnt / max(_ytf.size, 1)) * abs(_ef - _mp)
                        _bins.append({
                            "bin": f"{_lo:.1f}-{_hi:.1f}",
                            "count": _cnt,
                            "mean_pred": round(_mp, 4),
                            "empirical_freq": round(_ef, 4),
                        })
                return {"ece": round(float(_ece), 4), "bins": _bins}

            _rel_by_var = {
                _vname: _rel_stats(_tyb[:, :, _vi], _tp_cal[:, :, _vi])
                for _vi, _vname in enumerate(VAR_CODES)
            }
            _rel_pooled = _rel_stats(_tyb, _tp_cal)
            _rel_bins = _rel_pooled["bins"]

            # Error-magnitude regression metrics (per variable)
            _reg_metrics = {}
            for _vi, _vname in enumerate(VAR_CODES):
                _diff = (_te_hat[:, :, _vi] - _tye[:, :, _vi]).ravel().astype(np.float64)
                _ok = np.isfinite(_diff)
                if _ok.any():
                    _d = _diff[_ok]
                    _reg_metrics[_vname] = {
                        "mae": round(float(np.mean(np.abs(_d))), 4),
                        "rmse": round(float(np.sqrt(np.mean(_d ** 2))), 4),
                        "bias": round(float(np.mean(_d)), 4),
                    }

            # Operational metrics at predeclared thresholds (per variable)
            _op_metrics = {}
            for _vi, _vname in enumerate(VAR_CODES):
                _rows_op = []
                _ytv = (_tyb[:, :, _vi].ravel() > 0.5)
                _ypv = np.clip(_tp_cal[:, :, _vi].ravel(), 0.0, 1.0)
                for _thr in (0.20, 0.35, 0.50, 0.70):
                    _pp = _ypv >= _thr
                    _tp_c = int((_pp & _ytv).sum())
                    _fp_c = int((_pp & ~_ytv).sum())
                    _fn_c = int((~_pp & _ytv).sum())
                    _rows_op.append({
                        "threshold": _thr,
                        "precision": round(_tp_c / max(_tp_c + _fp_c, 1), 4),
                        "pod_recall": round(_tp_c / max(_tp_c + _fn_c, 1), 4),
                        "far": round(_fp_c / max(_tp_c + _fp_c, 1), 4),
                        "csi": round(_tp_c / max(_tp_c + _fp_c + _fn_c, 1), 4),
                    })
                _op_metrics[_vname] = _rows_op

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
                "pipeline_version": "BustNet-V3.1-Real",
                "corpus_mode": staging_summary.get("corpus_mode", corpus_mode_ui.value),
                "platt_params": _platt_params,
                "platt_diagnostics": _platt_diag,
                "gefs_meta_blender": _blender_params,
                "recommended_thresholds": _rec_thresholds,
                "independent_unit": "cycle",
                "test_cycles": len(_test_dirs),
                "focused_event_cycles": len(_ev_idxs),
                "gefs_covered_test_cycles": len(_test_has_gefs),
                "benchmark_table": _summary_rows,
                "focused_event_benchmark_table": _focused_rows,
                "by_lead_day": _by_lead,
                "block_bootstrap_95ci": _boot_cis,
                "reliability_bins": _rel_bins,
                "reliability_by_variable": _rel_by_var,
                "pooled_ece_diagnostic_only": _rel_pooled["ece"],
                "regression_metrics": _reg_metrics,
                "operational_metrics": _op_metrics,
                "case_studies_2023": _case_rows,
            }
            (_weights_dir / "calibration.json").write_text(
                json.dumps(
                    {
                        "platt_params": _platt_params,
                        "diagnostics": _platt_diag,
                        "gefs_meta_blender": _blender_params,
                        "recommended_thresholds": _rec_thresholds,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (_weights_dir / "eval_2023_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

            _hist_file = _weights_dir / "train_history.json"
            _man_file = Path(work_dir_ui.value) / "processed_corpus" / "manifest.json"
            _dl_items = [
                mo.download(data=lambda: _ckpt_path.read_bytes(), filename="bustnet_real_best.pt", label="Download bustnet_real_best.pt (53 MB)"),
                mo.download(data=lambda: (_weights_dir / "calibration.json").read_bytes(), filename="calibration.json", label="Download calibration.json"),
                mo.download(data=lambda: (_weights_dir / "eval_2023_report.json").read_bytes(), filename="eval_2023_report.json", label="Download eval_2023_report.json"),
            ]
            if _hist_file.exists():
                _dl_items.append(mo.download(data=lambda: _hist_file.read_bytes(), filename="train_history.json", label="Download train_history.json"))
            if _man_file.exists():
                _dl_items.append(mo.download(data=lambda: _man_file.read_bytes(), filename="manifest.json", label="Download corpus manifest.json"))
            _dl_row = mo.hstack(
                _dl_items,
                justify="start",
                gap=1,
            )

            _eval_view = mo.vstack(
                [
                    mo.md(
                        f"""
                        ### Held-Out 2023 Benchmark Complete (`{len(_test_dirs)}` test cycles, `{len(_test_has_gefs)}` with GEFS spread)
                        - **Fitted 2022 Platt Calibration (`a * logit + b`):** `{_platt_params}`
                        - **Artifacts Saved:** `{_weights_dir / 'calibration.json'}` and `{_weights_dir / 'eval_2023_report.json'}`
                        """
                    ),
                    _dl_row,
                    mo.md("#### 1. Model vs Baselines (PR-AUC, Brier Score, Brier Skill Score)"),
                    mo.ui.table(_summary_rows, page_size=25),
                    mo.md("#### 2. Calibration Reliability Bins (Calibrated BustNet on Held-Out 2023)"),
                    mo.ui.table(_rel_bins, page_size=15),
                    mo.md("#### 3. 2023 Indian Case Studies (Biparjoy, Mocha, Michaung, Monsoon)"),
                    mo.ui.table(_case_rows, page_size=10) if _case_rows else mo.md("*No matching case study dates in active test split.*"),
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
