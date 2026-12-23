# Phase 0 Path & Configuration Audit (Frozen V2 Baseline)

Recorded at commit `645b7b662e0d1d09b3a11bcbcf8f300057762a52` (no config files modified in Phase 0).

## 1. Local vs Docker Model Path Mapping

| Artifact | Local Repository Path | Docker Container Path (`docker-compose.yml`) | Notes |
|---|---|---|---|
| PyTorch checkpoint | `backend/app/ml/weights/bustnet_real_best.pt` | `/app/app/ml/weights/bustnet_real_best.pt` | Mounted read-only via `./backend/app/ml/weights:/app/app/ml/weights:ro` |
| ONNX export | `backend/app/ml/weights/bustnet.onnx` | `/app/app/ml/weights/bustnet.onnx` | Auto-discovered sibling of `weights_path` in `InferenceRunner.load()` |
| Platt calibration | `backend/app/ml/weights/calibration.json` | `/app/app/ml/weights/calibration.json` | Auto-discovered sibling unless `CALIBRATION_PATH` overrides |
| Norm stats | `backend/app/ml/norm_stats.json` | `/app/app/ml/norm_stats.json` | Copied into container by `COPY app ./app` |
| Eval report | `backend/app/ml/weights/eval_2023_report.json` | `/app/app/ml/weights/eval_2023_report.json` | Tracked in Git and mounted into container |
| Artifacts dir | `backend/artifacts/` | `/app/artifacts` | Named Docker volume `tensor_data:/app/artifacts` |

## 2. Confirmed Mismatches / Gaps Recorded for Later Phases

1. **`.env.example` mismatch (Phase 7 / 12):**
   - `.env.example` line 6 comments out `# MODEL_WEIGHTS_PATH=backend/app/ml/weights/bustnet_real_2019.pt` (older filename) and line 7 leaves `MODEL_WEIGHTS_PATH=` empty.
   - The actual V2 checkpoint filename is `bustnet_real_best.pt`.
   - `CALIBRATION_PATH`, `AUTO_SYNC_GFS`, and `AUTO_SYNC_INTERVAL_HOURS` are missing from `.env.example`.
2. **Relative path risk in Docker (Phase 7 / 12):**
   - `InferenceRunner.load()` resolves relative `MODEL_WEIGHTS_PATH` via `_BACKEND_ROOT.parent / weights_path`. Inside Docker `_BACKEND_ROOT` is `/app`, so `_BACKEND_ROOT.parent` is `/`, meaning `backend/app/ml/weights/...` resolves to `/backend/app/ml/weights/...` (WRONG inside container!). Docker should use `/app/app/ml/weights/bustnet_real_best.pt`.
3. **Git distribution gap (Phase 7):**
   - `*.pt` and `*.onnx` are ignored in `.gitignore`, so clean clones do not receive V2 weights automatically until a versioned release/download mechanism is added in Phase 7.
4. **Live Docker daemon status:**
   - `com.docker.service` on this Windows host is `Stopped` (`Manual`) and cannot be started from a non-elevated shell; live container verification remains deferred until Docker Desktop is started.
