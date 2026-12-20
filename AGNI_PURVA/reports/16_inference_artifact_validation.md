# Suraksha Phase 9.1 — Inference Artifact & Schema Validation Report

## 1. Artifact Audit Finding & Resolution
- **Initial Gap Found:** `scripts/11_sensor_training_framework.py` saved `config.json`, `train_log.json`, `test_predictions.parquet`, and curves, but did **not** serialize the fitted model binaries (`model.joblib`, `imputer.joblib`, `scaler.joblib`, `train_feature_bounds.json`).
- **Resolution (`scripts/13_serialize_and_verify_models.py`):** Serialized all artifacts for Pipelines A, B, C, and D strictly from `train` splits and verified **exact bit-for-bit reproduction (`max_prob_diff_vs_saved = 0.0`)** against saved `test_predictions.parquet` for Pipelines A, B, and C.

## 2. Independent Inference Modules & Common Schema
Created `inference/schema.py` (`PredictionOutput`) and 4 standalone modules (`inference/pipeline_A_anomaly.py`, `pipeline_B_chemical_fire.py`, `pipeline_C_electrical_fault.py`, `pipeline_D_preignition.py`).
- **Confidence Calculation:** `max(p, 1 - p)` from calibrated/logistic model probability (`0.0` when `UNKNOWN / UNCLASSIFIED`).
- **Risk Level Mapping:** `UNKNOWN` (abstained), `HIGH` (`p >= 0.85`), `MEDIUM` (`0.50 <= p < 0.85`), `LOW` (`0.25 <= p < 0.50`), `MINIMAL` (`p < 0.25`).
