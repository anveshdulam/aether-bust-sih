"""Export BustNet to ONNX and benchmark CPU inference latency (PyTorch vs ONNX Runtime)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from app.constants import C, H, T, W  # noqa: E402
from app.ml.architecture import BustNet  # noqa: E402


class _BustNetTupleWrapper(torch.nn.Module):
    def __init__(self, core: BustNet):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.core(x)
        return out["bust"], out["error"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export BustNet to ONNX and benchmark CPU latency.")
    parser.add_argument("--weights", default=str(BACKEND / "app" / "ml" / "weights" / "bustnet_real_best.pt"))
    parser.add_argument("--out", default=str(BACKEND / "app" / "ml" / "weights" / "bustnet.onnx"))
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        fallback = BACKEND / "app" / "ml" / "weights" / "bustnet_real_4years.pt"
        if not fallback.is_file():
            raise SystemExit(f"Weights not found: {args.weights}")
        weights_path = fallback

    model = BustNet().eval()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    wrapped = _BustNetTupleWrapper(model).eval()

    dummy = torch.randn(1, T, C, H, W, dtype=torch.float32)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapped,
        dummy,
        str(out_path),
        input_names=["x"],
        output_names=["bust", "error"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported ONNX: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

    with torch.no_grad():
        _ = wrapped(dummy)
        pt_times = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            pt_bust, pt_err = wrapped(dummy)
            pt_times.append((time.perf_counter() - t0) * 1000.0)

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    x_np = dummy.numpy()
    _ = sess.run(None, {"x": x_np})
    ort_times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        ort_bust, ort_err = sess.run(None, {"x": x_np})
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    max_diff_b = float(np.max(np.abs(pt_bust.numpy() - ort_bust)))
    max_diff_e = float(np.max(np.abs(pt_err.numpy() - ort_err)))
    print(f"PyTorch CPU median : {np.median(pt_times):.1f} ms")
    print(f"ONNX RT CPU median : {np.median(ort_times):.1f} ms")
    print(f"Parity max |diff|  : bust={max_diff_b:.2e}, error={max_diff_e:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
