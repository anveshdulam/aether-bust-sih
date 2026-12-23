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
from app.ml.evaluation import (  # noqa: E402
    DEFAULT_OPERATIONAL_THRESHOLDS,
    block_bootstrap_ci,
    compute_operational_metrics,
    compute_stratified_reliability,
    evaluate_threshold_sensitivity,
    score_classification,
    score_regression,
)
from app.ml.schema import load_target_schema  # noqa: E402


def _load_norm_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stats = json.loads(path.read_text(encoding="utf-8"))
    mu = np.asarray(stats["MU"], dtype=np.float32).reshape(1, C, 1, 1)
    sigma = np.asarray(stats["SIGMA"], dtype=np.float32).reshape(1, C, 1, 1)
    sigma = np.where(np.abs(sigma) < 1e-8, np.float32(1.0), sigma)
    return mu, sigma


def _score(y_true: np.ndarray, y_prob: np.ndarray, train_rate: float | None = None) -> dict:
    return score_classification(y_true, y_prob, train_climatology_rate=train_rate)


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
    parser.add_argument("--train-rates-json", default="", help="Optional JSON mapping var->train base rate for operational BSS reference.")
    parser.add_argument("--out-json", default="", help="Optional path to save full Phase 4 evaluation report JSON.")
    parser.add_argument("--bootstrap-resamples", type=int, default=200)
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
    train_rates: dict[str, float] = {}
    if args.train_rates_json and Path(args.train_rates_json).is_file():
        train_rates = json.loads(Path(args.train_rates_json).read_text(encoding="utf-8"))

    raw_probs, cal_probs, y_trues, err_preds, err_trues = [], [], [], [], []
    has_all_ye = True

    for cdir in cycle_dirs:
        x = np.load(cdir / "X.npy").astype(np.float32)
        if x.ndim == 5:
            x = x[0]
        yb = np.load(cdir / "Yb_true.npy").astype(np.float32)
        ye_path = cdir / "Ye_true.npy"
        if ye_path.is_file():
            err_trues.append(np.load(ye_path).astype(np.float32))
        else:
            has_all_ye = False
        x[:, 1] = np.log1p(np.maximum(x[:, 1], 0.0))
        x = (x - mu) / sigma
        with torch.no_grad():
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            out = model(xt)
            pb = out["bust"].squeeze(0).cpu().numpy()
            if "error" in out:
                err_preds.append(out["error"].squeeze(0).cpu().numpy())
            elif "err" in out:
                err_preds.append(out["err"].squeeze(0).cpu().numpy())
        raw_probs.append(pb)
        cal_probs.append(calibrator.calibrate(pb))
        y_trues.append(yb)

    rp = np.stack(raw_probs)
    cp = np.stack(cal_probs)
    yt = np.stack(y_trues)

    # Climatology = fixed train-split rate if supplied, else clearly labeled oracle fallback
    pers = np.zeros_like(cp)
    for i in range(len(cycle_dirs)):
        if i == 0:
            for v, vc in enumerate(VAR_CODES):
                pers[i, :, v] = float(train_rates.get(vc, yt[:, :, v].mean()))
        else:
            pers[i] = np.broadcast_to(yt[i - 1, 0:1], pers[i].shape)

    print("\n--- Local Processed Cycles Benchmark ---")
    print(f"{'Var':<6} {'Model':<22} {'Rate':>7} {'PR-AUC':>8} {'AUROC':>8} {'Brier':>8} {'BSS':>8} {'Ref':<12}")
    benchmark_rows = []
    for vi, vcode in enumerate(VAR_CODES):
        tr_ref = float(train_rates[vcode]) if vcode in train_rates else None
        clim = np.full_like(yt[:, :, vi], tr_ref if tr_ref is not None else float(yt[:, :, vi].mean()))
        for label, pred in [
            ("Climatology", clim),
            ("Persistence", pers[:, :, vi]),
            ("BustNet (Raw)", rp[:, :, vi]),
            ("BustNet (Calibrated)", cp[:, :, vi]),
        ]:
            m = _score(yt[:, :, vi], pred, train_rate=tr_ref)
            benchmark_rows.append({"variable": vcode, "model": label, **m})
            pr_s = f"{m['pr_auc']:>8.4f}" if m.get("pr_auc") is not None else f"{'n/a':>8}"
            auc_s = f"{m['auroc']:>8.4f}" if m.get("auroc") is not None else f"{'n/a':>8}"
            bss_s = f"{m['bss']:>8.4f}" if m.get("bss") is not None else f"{'n/a':>8}"
            print(
                f"{vcode:<6} {label:<22} {m['base_rate']:>7.4f} {pr_s} "
                f"{auc_s} {m['brier']:>8.4f} {bss_s} {m['reference_source']:<12}"
            )

    reliability = compute_stratified_reliability(yt, cp, var_codes=VAR_CODES)
    operational = {
        vcode: compute_operational_metrics(yt[:, :, vi], cp[:, :, vi], thresholds=DEFAULT_OPERATIONAL_THRESHOLDS)
        for vi, vcode in enumerate(VAR_CODES)
    }
    bootstrap_cis = {
        vcode: {
            "brier": block_bootstrap_ci(
                yt[:, :, vi],
                cp[:, :, vi],
                lambda a, b, _r=(float(train_rates[vcode]) if vcode in train_rates else None): score_classification(a, b, _r)["brier"],
                n_resamples=args.bootstrap_resamples,
            ),
            "pr_auc": block_bootstrap_ci(
                yt[:, :, vi],
                cp[:, :, vi],
                lambda a, b, _r=(float(train_rates[vcode]) if vcode in train_rates else None): score_classification(a, b, _r)["pr_auc"],
                n_resamples=args.bootstrap_resamples,
            ),
        }
        for vi, vcode in enumerate(VAR_CODES)
    }

    regression = {}
    threshold_sensitivity = {}
    if has_all_ye and len(err_preds) == len(err_trues):
        ep = np.stack(err_preds)
        et = np.stack(err_trues)
        tschema = load_target_schema()
        thr_map = {tg["code"]: tg["sensitivity_thresholds"] for tg in tschema["targets"]}
        for vi, vcode in enumerate(VAR_CODES):
            regression[vcode] = score_regression(et[:, :, vi], ep[:, :, vi], bust_mask=yt[:, :, vi])
            threshold_sensitivity[vcode] = evaluate_threshold_sensitivity(
                np.abs(et[:, :, vi]), cp[:, :, vi], thr_map[vcode]
            )

    if args.out_json:
        out_payload = {
            "cycles": len(cycle_dirs),
            "independent_unit": "cycle",
            "benchmark_table": benchmark_rows,
            "reliability_stratified": reliability,
            "operational_metrics": operational,
            "block_bootstrap_95ci": bootstrap_cis,
            "regression_metrics": regression,
            "threshold_sensitivity": threshold_sensitivity,
        }
        Path(args.out_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(f"\nSaved Phase 4 evaluation report: {args.out_json}")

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
