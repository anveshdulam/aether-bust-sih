import os
import json
from pathlib import Path

import numpy as np
import torch

from app.config import get_settings
from app.constants import SEED, T, C, H, W, V, VAR_CODES, W_CONF
from app.ml.architecture import BustNet
from app.ml.artifacts_manifest import ArtifactIntegrityError, compute_sha256, resolve_artifact_path, verify_sha256
from app.ml.calibration import PlattCalibrator
from app.ml.confidence import confidence_index
from app.ml.masking import extract_blobs
from app.ml.baseline import BaselineDetector
from app.ml.fusion import FusionEngine, Severity


# Determinism block, executed at import (TRD 2.6).
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))


# backend/app/ml/inference.py -> backend/
_BACKEND_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_ARTIFACTS_ROOT = _BACKEND_ROOT / "artifacts"


class InferenceResult:
    """Outputs of one forecast-run inference (TRD 2.6 shapes)."""

    def __init__(self, bust, error, confidence, blobs, severity=None):
        self.bust = bust
        # float32 [10, 4, 128, 128]

        self.error = error
        # float32 [10, 4, 128, 128]

        self.confidence = confidence
        # float32 [10, 128, 128]

        self.blobs = blobs
        # list[BustBlob], aggregate P_agg blobs
        
        self.severity = severity
        # int8 [10, 128, 128] enum mapped severity


class InferenceRunner:

    def __init__(self, artifacts_root=None):
        self.model = None
        self.baseline = BaselineDetector()
        self.fusion = FusionEngine()

        # Use CUDA when available, otherwise CPU.
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.weights_path = None
        self.weights_sha256 = None
        self.calibration_path = None
        self.onnx_path = None
        self.ort_session = None
        self.calibrator = PlattCalibrator()
        self.fallback_mode = False

        self.artifacts_root = (
            Path(artifacts_root)
            if artifacts_root
            else _DEFAULT_ARTIFACTS_ROOT
        )

    @property
    def is_loaded(self) -> bool:
        return self.model is not None or self.fallback_mode

    def load(self, weights_path=None):
        """
        Build BustNet and load the trained checkpoint.

        If weights_path is not explicitly supplied, the path is
        read from MODEL_WEIGHTS_PATH in the project's .env file.
        """

        torch.manual_seed(SEED)

        # Create the exact same BustNet architecture used during training.
        self.model = BustNet()

        # ---------------------------------------------------------
        # 1. Get checkpoint path
        # ---------------------------------------------------------
        if not weights_path:
            weights_path = get_settings().MODEL_WEIGHTS_PATH

        if not weights_path:
            print("WARNING: MODEL_WEIGHTS_PATH is not configured. Falling back to statistical baseline.")
            self.fallback_mode = True
            return

        weights_path = Path(weights_path)

        # ---------------------------------------------------------
        # 2. Resolve relative path (supports local repo root and Docker /app)
        # ---------------------------------------------------------
        weights_path = resolve_artifact_path(weights_path, _BACKEND_ROOT)

        # ---------------------------------------------------------
        # 3. Verify checkpoint exists and optional SHA-256 matches
        # ---------------------------------------------------------
        if not weights_path.exists():
            print(f"WARNING: BustNet checkpoint not found: {weights_path}. Falling back to statistical baseline.")
            self.fallback_mode = True
            return

        expected_sha = get_settings().MODEL_EXPECTED_SHA256.strip()
        if expected_sha:
            self.weights_sha256 = verify_sha256(weights_path, expected_sha)
        else:
            self.weights_sha256 = compute_sha256(weights_path)

        # ---------------------------------------------------------
        # 4. Safe weights-only strict loading
        # ---------------------------------------------------------
        state = torch.load(
            weights_path,
            map_location=self.device,
            weights_only=True,
        )

        self.model.load_state_dict(state, strict=True)

        self.weights_path = str(weights_path)

        # ---------------------------------------------------------
        # 5. Move model to GPU/CPU
        # ---------------------------------------------------------
        self.model.to(self.device)

        # ---------------------------------------------------------
        # 6. Evaluation mode
        # ---------------------------------------------------------
        self.model.eval()

        # Load optional Platt calibration alongside real weights when configured or co-located.
        cal_setting = get_settings().CALIBRATION_PATH.strip()
        if cal_setting.lower() == "none":
            self.calibrator = PlattCalibrator()
        elif cal_setting:
            cal_path = Path(cal_setting)
            if not cal_path.is_absolute():
                cal_path = _BACKEND_ROOT.parent / cal_path
            self.calibrator = PlattCalibrator.from_file(cal_path)
            if self.calibrator.is_active:
                self.calibration_path = str(cal_path)
        else:
            sibling_cal = weights_path.parent / "calibration.json"
            if sibling_cal.is_file():
                self.calibrator = PlattCalibrator.from_file(sibling_cal)
                if self.calibrator.is_active:
                    self.calibration_path = str(sibling_cal)

        # Load sibling ONNX Runtime graph on CPU when available for faster forward passes;
        # PyTorch self.model stays resident for Captum XAI gradients (Integrated Gradients / Grad-CAM).
        self.ort_session = None
        self.onnx_path = None
        sibling_onnx = weights_path.parent / "bustnet.onnx"
        if self.device.type == "cpu" and sibling_onnx.is_file():
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                threads = int(os.environ.get("TORCH_NUM_THREADS", "1"))
                sess_opts.intra_op_num_threads = threads
                sess_opts.inter_op_num_threads = 1
                self.ort_session = ort.InferenceSession(
                    str(sibling_onnx),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self.onnx_path = str(sibling_onnx)
            except Exception as exc:
                print(f"WARNING: Failed to initialize ONNX Runtime ({exc}); using PyTorch CPU.")

        print(f"BustNet loaded: {weights_path} (sha256={self.weights_sha256[:16]}...)")
        if self.ort_session is not None:
            print(f"ONNX Runtime CPU active: {self.onnx_path}")
        if self.calibrator.is_active:
            print(f"Platt calibration loaded: {self.calibration_path}")
        print(f"Device: {self.device}")

        if self.device.type == "cuda":
            print(
                f"GPU: {torch.cuda.get_device_name(0)}"
            )

    def warmup(self):

        if self.model is None:
            self.load()

        if self.ort_session is not None:
            self.ort_session.run(None, {"x": np.zeros((1, T, C, H, W), dtype=np.float32)})
            return

        with torch.no_grad():
            self.model(
                torch.zeros(
                    1,
                    T,
                    C,
                    H,
                    W,
                    device=self.device,
                )
            )

    def run_dir(self, run_id: str) -> Path:
        return self.artifacts_root / run_id

    def normalize(
        self,
        X: np.ndarray,
        norm_stats_path=None,
    ) -> np.ndarray:
        """
        TRD 2.2.1:
        tp (channel 1) is log1p-transformed,
        then every channel is standardized with
        the fixed per-channel MU/SIGMA.
        """

        Xn = np.array(
            X,
            dtype=np.float32,
            copy=True,
        )

        # Transform precipitation channel.
        Xn[:, :, 1] = np.log1p(
            np.maximum(
                Xn[:, :, 1],
                0.0,
            )
        )

        mu = np.zeros(
            C,
            dtype=np.float32,
        )

        sigma = np.ones(
            C,
            dtype=np.float32,
        )

        if (
            norm_stats_path
            and os.path.exists(norm_stats_path)
        ):
            with open(
                norm_stats_path,
                "r",
                encoding="utf-8",
            ) as fh:

                stats = json.load(fh)

            mu = np.asarray(
                stats["MU"],
                dtype=np.float32,
            )

            sigma = np.asarray(
                stats["SIGMA"],
                dtype=np.float32,
            )

        sigma = np.where(
            np.abs(sigma) < 1e-8,
            np.float32(1.0),
            sigma,
        )

        return (
            (
                Xn
                - mu.reshape(
                    1,
                    1,
                    C,
                    1,
                    1,
                )
            )
            / sigma.reshape(
                1,
                1,
                C,
                1,
                1,
            )
        ).astype(np.float32)

    def ensure_inputs(
        self,
        run_id: str,
    ) -> Path:
        """
        Materialize the synthetic inputs for run_id
        if they are not on disk yet.
        """

        d = self.run_dir(run_id)

        if not (d / "X.npy").exists():

            from data.generator import generate_run

            d.mkdir(
                parents=True,
                exist_ok=True,
            )

            generate_run(
                run_id,
                str(d),
            )

        return d

    def run(
        self,
        run_id: str,
    ) -> InferenceResult:
        """
        Load X for run_id, infer, persist the output grids,
        and return the result.
        """

        d = self.ensure_inputs(run_id)

        if (d / "bust.npy").exists() and (d / "error.npy").exists() and (d / "confidence.npy").exists():
            return InferenceResult(
                np.load(d / "bust.npy"),
                np.load(d / "error.npy"),
                np.load(d / "confidence.npy"),
                [],
                None
            )

        X = np.load(
            d / "X.npy"
        ).astype(np.float32)

        X = self.normalize(
            X,
            norm_stats_path=d / "norm_stats.json",
        )

        result = self.run_tensor(X)

        np.save(
            d / "bust.npy",
            result.bust,
        )

        np.save(
            d / "error.npy",
            result.error,
        )

        np.save(
            d / "confidence.npy",
            result.confidence,
        )

        return result

    def run_tensor(
        self,
        X_npy: np.ndarray,
    ) -> InferenceResult:

        if not self.is_loaded:
            self.load()

        # --- 1. Deep Learning Layer (BustNet) ---
        if self.fallback_mode or self.model is None:
            # Fallback: ML probabilities are zeroed out (rely entirely on baseline fusion)
            Yb = np.zeros((T, V, H, W), dtype=np.float32)
            Ye = np.zeros((T, V, H, W), dtype=np.float32)
        elif self.ort_session is not None:
            ort_bust, ort_err = self.ort_session.run(None, {"x": np.asarray(X_npy, dtype=np.float32)})
            Yb = np.asarray(ort_bust[0], dtype=np.float32)
            Ye = np.asarray(ort_err[0], dtype=np.float32)
            if self.calibrator.is_active:
                Yb = self.calibrator.calibrate(Yb)
        else:
            with torch.no_grad():
                X_t = torch.as_tensor(
                    np.asarray(X_npy, dtype=np.float32),
                    device=self.device,
                )
                
                out = self.model(X_t)
                Yb = out["bust"].cpu().numpy()[0]
                Ye = out["error"].cpu().numpy()[0]
                if self.calibrator.is_active:
                    Yb = self.calibrator.calibrate(Yb)

        conf_ml = confidence_index(Yb)  # [10, 128, 128] in [0.0, 1.0]

        # Derive severity deterministically from calibrated BustNet outputs when loaded;
        # fall back to raw physical anomaly threshold check only when no model weights exist.
        if self.fallback_mode or self.model is None:
            forecast_v = np.asarray(X_npy[0, :, :V], dtype=np.float32)
            baseline_flags_4d = self.baseline.detect_busts(np.abs(forecast_v))
            fused_conf, severity_map = self.fusion.fuse(baseline_flags_4d, conf_ml)
        else:
            fused_conf = conf_ml
            p_max = np.max(Yb, axis=1)
            severity_map = np.zeros_like(p_max, dtype=np.int8)
            severity_map = np.where(p_max > 0.25, np.int8(1), severity_map)
            severity_map = np.where(p_max > 0.50, np.int8(2), severity_map)
            severity_map = np.where(p_max > 0.70, np.int8(3), severity_map)

        blobs = []
        for t in range(T):
            # Extract blobs where severity is High or Critical (>= 2)
            fused_layer = (severity_map[t] >= 2).astype(np.float32) * fused_conf[t]
            for b in extract_blobs(fused_layer):
                b.lead_time = t + 1
                blobs.append(b)

        return InferenceResult(
            Yb,
            Ye,
            fused_conf,
            blobs,
            severity=severity_map,
        )