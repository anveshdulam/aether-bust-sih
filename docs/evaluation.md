==================================================
 AETHER-BUST: Evaluation Engine (Phase 1)
==================================================
Data Source: SYNTHETIC-INJECTED BUSTS
Note: Evaluating on simulated tensors with artificially injected bust events.

--- Baseline (Thresholds Only) ---
Precision: 0.952 | Recall: 0.499 | F1: 0.655 | FPR: 0.003
--- BustNet (Deep Learning) ---
Precision: 0.360 | Recall: 0.546 | F1: 0.434 | FPR: 0.103
--- Fused (Baseline + BustNet) ---
Precision: 0.952 | Recall: 0.499 | F1: 0.655 | FPR: 0.003

CONCLUSION:
The fusion layer enforces statistical baseline agreement, reducing the raw ML model's high false positive rate (FPR 0.103 vs 0.003). However, on this synthetic benchmark, the fused output is identical to the baseline threshold rule (F1 0.655), confirming that real meteorological skill gains must be evaluated on real held-out NWP data.
