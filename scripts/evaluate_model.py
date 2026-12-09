"""Honest real-data evaluation CLI for AETHER-BUST (PR-AUC, AUROC, Brier, BSS).

Evaluates BustNet (with optional Platt calibration) against Climatology and
Persistence baselines on real processed NWP cycles (`X.npy`, `Yb_true.npy`,
`Ye_true.npy`, optional `gefs_spread.npy`), and optionally summarizes the
held-out 2023 Cloud Marimo report (`eval_2023_report.json`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

from app.constants import C, V, VAR_CODES  # noqa: E402
from app.ml.architecture import BustNet  # noqa: E402
from app.ml.calibration import PlattCalibrator  # noqa: E402


def _load_norm_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stats = json.loads(path.read_text(encoding="utf-8"))
    mu = np.asarray(stats["MU"], dtype=np.float32).reshape(1, C, 1, 1)
    sigma = np.asarray(stats["SIGMA"], dtype=np.float32).reshape(1, C, 1, 1)
    sigma = np.where(np.abs(sigma) < 1e-8, np.float32(1.0), sigma)
    return mu, sigma


def _score(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float32).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float32).ravel(), 0.0, 1.0)
    br = float(brier_score_loss(yt, yp))
    base = float(yt.mean())
    br_clim = base * (1.0 - base)
    bss = (1.0 - (br / br_clim)) if br_clim > 1e-9 else float("nan")
    has_both = 0.0 < float(yt.sum()) < float(yt.size)
    pr = float(average_precision_score(yt, yp)) if has_both else 0.0
    auc = float(roc_auc_score(yt, yp)) if has_both else 0.5
    return {
        "base_rate": base,
        "pr_auc": pr,
        "auroc": auc,
        "brier": br,
        "bss": bss,
    }


def _find_cycle_dirs(data_dir: Path) -> list[Path]:
    if not data_dir.exists():
        return []
    return sorted(
        p.parent
        for p in data_dir.rglob("X.npy")
        if (p.parent / "Yb_true.npy").is_file()
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate BustNet on real NWP cycles.")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--weights", default=str(BACKEND / "app" / "ml" / "weights" / "bustnet_real_best.pt"))
    parser.add_argument("--calibration", default=str(BACKEND / "app" / "ml" / "weights" / "calibration.json"))
    parser.add_argument("--norm-stats", default=str(BACKEND / "app" / "ml" / "norm_stats.json"))
    parser.add_argument("--report-json", default=str(BACKEND / "app" / "ml" / "weights" / "eval_2023_report.json"))
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        fallback = BACKEND / "app" / "ml" / "weights" / "bustnet_real_4years.pt"
        if fallback.is_file():
            weights_path = fallback
        else:
            raise SystemExit(f"Weights file not found: {args.weights}")

    cycle_dirs = _find_cycle_dirs(Path(args.data_dir))
    if not cycle_dirs:
        raise SystemExit(f"No real processed cycles (X.npy + Yb_true.npy) found under {args.data_dir}")

    print("==================================================")
    print(" AETHER-BUST: Real-Data Evaluation Engine")
    print("==================================================")
    print(f"Weights     : {weights_path}")
    print(f"Calibration : {args.calibration}")
    print(f"Data Dir    : {args.data_dir} ({len(cycle_dirs)} cycle(s))")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BustNet().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    calibrator = PlattCalibrator.from_file(args.calibration)
    print(f"Platt Calib : {'ACTIVE' if calibrator.is_active else 'INACTIVE (raw logits)'}")

    mu, sigma = _load_norm_stats(Path(args.norm_stats))
    raw_probs, cal_probs, y_trues = [], [], []

    for cdir in cycle_dirs:
        x = np.load(cdir / "X.npy").astype(np.float32)
        if x.ndim == 5:
            x = x[0]
        yb = np.load(cdir / "Yb_true.npy").astype(np.float32)
        x[:, 1] = np.log1p(np.maximum(x[:, 1], 0.0))
        x = (x - mu) / sigma
        with torch.no_grad():
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            pb = model(xt)["bust"].squeeze(0).cpu().numpy()
        raw_probs.append(pb)
        cal_probs.append(calibrator.calibrate(pb))
        y_trues.append(yb)

    rp = np.stack(raw_probs)
    cp = np.stack(cal_probs)
    yt = np.stack(y_trues)

    # Climatology = empirical mean of evaluated slice (constant reference); Persistence = prior cycle Day 1
    pers = np.zeros_like(cp)
    for i in range(len(cycle_dirs)):
        if i == 0:
            for v in range(V):
                pers[i, :, v] = float(yt[:, :, v].mean())
        else:
            pers[i] = np.broadcast_to(yt[i - 1, 0:1], pers[i].shape)

    print("\n--- Local Processed Cycles Benchmark ---")
    print(f"{'Var':<6} {'Model':<22} {'Rate':>7} {'PR-AUC':>8} {'AUROC':>8} {'Brier':>8} {'BSS':>8}")
    for vi, vcode in enumerate(VAR_CODES):
        clim = np.full_like(yt[:, :, vi], float(yt[:, :, vi].mean()))
        for label, pred in [
            ("Climatology", clim),
            ("Persistence", pers[:, :, vi]),
            ("BustNet (Raw)", rp[:, :, vi]),
            ("BustNet (Calibrated)", cp[:, :, vi]),
        ]:
            m = _score(yt[:, :, vi], pred)
            bss_str = f"{m['bss']:>8.4f}" if np.isfinite(m["bss"]) else f"{'n/a':>8}"
            print(
                f"{vcode:<6} {label:<22} {m['base_rate']:>7.4f} {m['pr_auc']:>8.4f} "
                f"{m['auroc']:>8.4f} {m['brier']:>8.4f} {bss_str}"
            )

    report_p = Path(args.report_json)
    if report_p.is_file():
        rep = json.loads(report_p.read_text(encoding="utf-8"))
        print(f"\n--- Held-Out 2023 Benchmark Report ({rep.get('test_cycles', '?')} cycles) ---")
        print(f"{'Var':<6} {'Model':<22} {'Rate':>7} {'PR-AUC':>8} {'AUROC':>8} {'Brier':>8} {'BSS':>8}")
        for r in rep.get("benchmark_table", []):
            print(
                f"{r['variable']:<6} {r['model']:<22} {r['base_rate']:>7.4f} "
                f"{r['pr_auc']:>8.4f} {r['auroc']:>8.4f} {r['brier']:>8.4f} {r['bss']:>8.4f}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
