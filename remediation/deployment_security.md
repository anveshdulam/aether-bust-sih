# Phase 12 — Deployment, Security & Reliability Hardening

## Changes Implemented
- **`docker-compose.yml`**:
  - Bound `mongo` (`27017`), `backend` (`8000`), and `frontend` (`5173`) strictly to `127.0.0.1` instead of `0.0.0.0`.
  - Set explicit container artifact paths (`MODEL_WEIGHTS_PATH=/app/app/ml/weights/bustnet_real_best.pt`, `CALIBRATION_PATH=/app/app/ml/weights/calibration.json`) matching the read-only mount `./backend/app/ml/weights:/app/app/ml/weights:ro`.
  - Changed restart policy from `always` to `unless-stopped`.
- **`docker-compose.prod.yml`**:
  - Removes MongoDB host port publishing completely (private `aether_net` network only).
  - Enforces mandatory `MONGO_ROOT_USER` / `MONGO_ROOT_PASSWORD` credentials and authenticated `MONGO_URI` & healthcheck.
  - Enforces `RESTRICT_TO_TRAINED_CYCLE_HOUR=true` and explicit container checkpoint paths.

## Verification Status
- `docker compose config --quiet` — validates syntax & interpolation.
- **Unrun on this host:** Live `docker compose up --build` could not be executed in the sandboxed shell because `com.docker.service` is `Stopped` (`Manual`) and starting Docker Desktop requires Administrator UAC on Windows.

## Verification Command Inside Running Container
```bash
docker compose exec backend python -c "import os; print(os.path.exists('/app/app/ml/weights/bustnet_real_best.pt'))"
curl -sf http://127.0.0.1:8000/health | python -m json.tool
```

## Remaining External-Deployment Recommendations (Before Public Hosting)
- Terminate TLS/HTTPS in a reverse proxy (Caddy / Nginx) in front of `frontend` and `backend`.
- Add API key / OAuth auth and per-IP rate limiting in front of expensive endpoints (`POST /api/v1/forecast-runs/sync-latest`, `POST /api/v1/chat`, `GET /api/v1/attribution`).
- Rotate any secrets via environment variables or secret manager — never commit `.env`.
- Pin and verify `MODEL_EXPECTED_SHA256` from `remediation/model_release/SHA256SUMS`.
