# Phase 14 — SIH Grand Finale Evidence Package & Judge Q&A Guide

**Branch:** `remediation/aether-bust-v3` (frozen V2 `master` preserved at `645b7b6`)

## 1. 3-Minute Evaluator Demo Flow
1. **Prove Artifact Integrity (15s):**
   ```bash
   python scripts/verify_model_artifacts.py
   ```
   Shows `5/5 [VERIFIED]` SHA-256 checks for `bustnet_real_best.pt`, `bustnet.onnx`, `calibration.json`, `eval_2023_report.json`, and `norm_stats.json`.
2. **Prove Runtime Provenance (15s):**
   ```bash
   curl -sf http://127.0.0.1:8000/health | python -m json.tool
   ```
   Shows `model_lifecycle`, `checkpoint_sha256`, `calibration_loaded`, `prediction_source`, `device`, and `load_error`.
3. **Show Dashboard Safeguards (60s):**
   - Point to TopBar badge: `GFS · Live`, `GFS · Stale (>36h)`, `Demo (synthetic)`, or `Model Unavailable`.
   - Hover badge to show UTC init time, age, model lifecycle, SHA-256 prefix, and calibration status.
   - Select **Bust Probability**, scrub Days 1–10, and click a high-risk cell to view non-causal XAI attribution (gated to verified checkpoints only).
   - Open **Analyst** and compare Day 1 vs Day 5 (computed directly from BustNet arrays, never hardcoded day-order heuristics).
   - Show **Draft Alert Feed (CAP)** export with human-review disclaimer.
4. **Show Scientific & Engineering Evidence (60s):**
   - `remediation/v2_baseline/` — frozen V2 baseline & cloud-only evidence gaps.
   - `remediation/target_definition.md` — `c10_v1` / `v4_gfs_era5_v1` contracts, `z500_offset_5820`, GFS-vs-ERA5 framing.
   - `remediation/evaluation_protocol.md` — fixed train-ref BSS, per-var/lead reliability, cycle/event block bootstrap CIs, regression & operational metrics, Platt bound-hit audit.
   - `remediation/model_release/model_card.md` — honest model card.
   - `remediation/release_gate_report.md` — executed checks (`35/35` backend remediation + sync tests, `3/3` Vitest, `tsc && vite build`, dev/prod Compose syntax).

## 2. Tough Judge Q&A (Honest, Defensible Answers)

**Q: Is this predicting exact observed weather failures?**
> No. Our target is the **GFS-vs-ERA5 verification discrepancy** at 0.25° resolution — ERA5 is a reanalysis reference, not point-station truth. Independent station/radar validation is on our next-step roadmap.

**Q: Why does BustNet lose to GEFS spread on `z500`?**
> On rare 500 hPa height busts (`1.46%` base rate), frozen V2 achieved `0.1427` PR-AUC (`0.8211` AUROC, `BSS +0.0033`) versus GEFS spread logistic at `0.3028` PR-AUC (`0.9683` AUROC, `BSS +0.1124`). Planetary-wave divergence is well captured by ensemble spread; BustNet's strongest reported V2 advantage is in surface/boundary-layer fields (`t2m`, `ws850`, and `tp` pending V3 re-verification).

**Q: Did you catch any issues in your earlier V2 pipeline?**
> Yes — we executed a 14-phase remediation (`remediation/aether-bust-v3`): added binary `eccodes` `stepRange` checks and removed zero-filling on missing `tp`/`cape`, separated a dedicated `calibration` split with `>= 10d` purge gaps and train-only stats, added stratified Platt sampling with bound-hit diagnostics (3 of 4 V2 params hit `a=2.5`), fixed fallback `no_bust=1.0 -> Critical` fusion and fake `"real"` run labeling, enforced `weights_only=True` + SHA-256 loading, gated XAI strictly to verified checkpoints with CPU/CUDA device alignment, and fixed chatbot `compare_days`/`region_stats`/provenance.

**Q: Have you retrained BustNet V3 yet?**
> Not yet. All code, validation guards, schema contracts, evaluation protocols, and full `train_history.json` / `manifest.json` export buttons are implemented and tested in `scripts/marimo_real_training.py`. Actual V3 GPU training requires running that notebook on Cloud Molab GPU (`remediation/v3_training_runbook.md`).

**Q: Are the 41.9M test grid values independent weather events?**
> No. They represent `64` correlated forecast cycles across cyclones and peak monsoon (`4` variables × `10` leads × `128 × 128`). Our Phase 4 evaluation protocol explicitly reports cycle- and event-cluster block bootstrap 95% confidence intervals.

**Q: Do your Integrated Gradients plots prove atmospheric causality?**
> No. They show which input channels most strongly shifted the model's predicted risk relative to the configured normalization-mean (`norm_stats.json` `MU`) baseline.
