# Suraksha Phase 9.7 — Central Sensor Inference API Architecture

## 1. Implemented FastAPI Service (`api/main.py`)
- **Endpoints Verified (`scripts/15_test_api_and_safety_controller.py`):**
  - `POST /api/v1/sensors/predict` (single reading + quality/OOD + safety directive)
  - `POST /api/v1/sensors/batch-predict` (windowed/batch inference + timestamp gap detection)
  - `GET /api/v1/models` & `GET /api/v1/models/{model_id}/status`
  - `GET /api/v1/health` & `GET /api/v1/metrics`
- **Safety Guarantees:** Unavailable models return **HTTP `503`** (never `NORMAL`/`SAFE`); timestamp gaps > `15s` and non-monotonic timestamps emit explicit `timestamp_warnings`; OOD/degraded inputs return `UNKNOWN / UNCLASSIFIED`.
- **Integration Test Status:** All 9 test cases passed (`health: 200`, `models: 200`, `unavailable_model_503: 503`, `batch_timestamp_gap: 200` with `timestamp_gap_detected_max_45.0s`).
