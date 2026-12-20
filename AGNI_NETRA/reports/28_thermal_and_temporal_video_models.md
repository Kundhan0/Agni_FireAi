# Suraksha Phase 10 — Thermal Anomaly & Temporal Video Models (Tasks 4 & 5)

## 1. Thermal Anomaly Detection (`CAM04` FLIR Motor ResNet18)
- **Metrics (`n_test = 76`):** `Precision = 1.0`, `Recall = 1.0`, `F1 = 1.0`, `PR-AUC = 1.0` (`val_thr = 0.2`).
- **Constraint:** Trained on colorized FLIR C5 JPEGs — classifies hotspots (`normal` vs `thermal_fault_bearing`), **not** calibrated radiometric `°C` regression.

## 2. Temporal Video Sequence Analysis (`CAM01` FIRESENSE)
- **Video-Disjoint Split (`35` train, `7` val, `7` test):**
| model                   |   val_thr |   precision |   recall |     f1 |   pr_auc |
|:------------------------|----------:|------------:|---------:|-------:|---------:|
| Temporal_Pooled_XGBoost |      0.25 |      0.3333 |   0.6667 | 0.4444 |   0.3873 |
| Temporal_GRU_Sequence   |      0.35 |      0.4    |   0.6667 | 0.5    |   0.4206 |
- **Scope:** Post-ignition fire/smoke vs negative/nuisance classification only (NOT pre-ignition prediction).
