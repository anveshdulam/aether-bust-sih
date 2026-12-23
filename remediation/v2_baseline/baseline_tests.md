# Phase 0 Baseline Verification Results (Frozen V2 @ `645b7b6`)

Executed on branch `remediation/aether-bust-v3` (branched from `master @ 645b7b6`) with zero code or artifact modifications.

## 1. Local Environment Discovery (`numpy` ABI Break)
- `backend/requirements.txt` pins `numpy==1.26.4`, `torch==2.3.1`, `scipy==1.13.1`, `netCDF4==1.6.5`.
- The current global Windows Python `3.11.9` environment has **`numpy==2.4.6`** installed (see `environment.json`), causing binary ABI incompatibilities with `torch==2.3.1`, `scipy==1.13.1`, and `netCDF4==1.6.5`.
- **Action needed before Phase 1 tests:** restore `numpy==1.26.4` (preferably inside an isolated `backend/.venv` so global packages are not disturbed).

## 2. Backend (`pytest -q`, MongoDB up, `AUTO_SYNC_GFS=false`)
- **Result:** `7 failed, 73 passed, 8 warnings, 2 errors in 101.67s (0:01:41)`
- **Errors (2):**
  - `tests/test_generator.py::test_generator_outputs` — `ValueError: numpy.dtype size changed` (`netCDF4`)
  - `tests/test_shapes.py::test_phase1_shapes` — `ValueError: numpy.dtype size changed` (`netCDF4`)
- **Failures (7):**
  - `tests/test_api.py::test_attribution` — `RuntimeError` (`torch` NumPy bridge broken by `numpy 2.4.6`)
  - `tests/test_export.py::test_netcdf_dims_and_cf_attrs` — `ValueError: numpy.dtype size changed` (`netCDF4`)
  - `tests/test_export.py::test_netcdf_confidence_layer_var_name` — `ValueError: numpy.dtype size changed` (`netCDF4`)
  - `tests/test_export.py::test_export_netcdf_endpoint` — `assert 422 == 200` (consequence of `netCDF4` import failure)
  - `tests/test_xai.py::test_gradcam_shape_and_range` — `RuntimeError: Numpy is not available` (`torch`)
  - `tests/test_xai.py::test_gradcam_respects_lead_time_index` — `RuntimeError: Numpy is not available` (`torch`)
  - `tests/test_xai.py::test_gradcam_regional_pooling` — `RuntimeError: Numpy is not available` (`torch`)
- *(Note: On `2026-12-14`, prior to the global `numpy` upgrade to `2.4.6`, the same backend test suite reported `82 passed, 2 warnings` at commit `1c82238`.)*

## 3. Frontend (`vitest`, `tsc && vite build`, Playwright E2E)
- **Vitest (`npm test -- --run`):** `1 passed (1)` file, `3 passed (3)` tests (`701ms`).
- **Build (`npm run build`):** `tsc && vite build` exited `0`, `3281 modules transformed`, built in `7.98s`.
- **Playwright E2E (`npx playwright test --reporter=list`):** `3 passed (10.0s)` (`UX-2`, `UX-3`, `UX-4`) against live FastAPI (`{"status":"ok","version":"1.0.0","mongo":"up","model_loaded":true}`).

## 4. Docker Live Test Status
- `docker compose config --quiet` passed previously with `0` warnings.
- Live `docker compose up --build` remains **not run** on this host because `com.docker.service` is `Stopped` (`Manual`) and cannot be started from a non-elevated shell.
