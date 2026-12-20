# AGNI MAP — Unified Multimodal Fire Intelligence System Architecture

**Version:** `1.0.0-advisory`  
**Status:** Advisory Research & Experimental Prototype (Non-Actuating)

## 1. Subsystem Separation

AGNI MAP integrates four decoupled layers without merging training targets or conflating pre-ignition risk with confirmed fire:

1. **AGNI-PURVA (Sensor Prediction & Anomaly Layer — `inference/`)**:
   - `pipeline_A_anomaly_ds14` (Isolation Forest, DS14 pump/valve anomaly)
   - `pipeline_B_chemical_fire_ds05` (XGBoost, DS05 chemical fire vs nuisance)
   - `pipeline_C_electrical_fault_ds15` (Random Forest, DS15 electrical fault)
   - `pipeline_D_preignition_research_ds01` (Research pre-ignition risk)
2. **AGNI-NETRA (Visual & Thermal Detection Layer — `camera/inference/`)**:
   - `yolo_fire_smoke_v2` (YOLO11s combined fire/smoke), `yolo_fire_only` (YOLO11s), `yolo_smoke_only` (YOLO11s)
   - `thermal_resnet` (ResNet18 colorized thermal hotspot classifier)
   - `temporal_video` (PyTorch GRU post-ignition sequence classifier)
   - `CameraHealthMonitor` + `EventTracker`
3. **AGNI-FUSION (`agni_map/fusion.py`, `agni_map/schema.py`)**:
   - Correlates `UnifiedSensorEvent` and `UnifiedCameraEvent` by `location_id` and `timestamp` (`max_sync_delta_s = 10.0s`).
   - Preserves `purva_pre_ignition_risk` separately from `netra_fire_detected`, `netra_smoke_detected`, and `netra_thermal_anomaly`.
   - Explicitly handles missing cameras (`SENSOR_ONLY`), missing sensors (`CAMERA_ONLY`), stale timestamps (`ASYNC_STALE`), OOD inputs (`UNKNOWN_OR_OOD`), and degraded streams (`CRITICAL_DEGRADED`).
   - Persists historical events to `agni_map/logs/historical_events.jsonl`.
4. **AGNI-GUARD (`agni_map/guard.py`)**:
   - Deterministic 6-tier safety priority controller:
     - **P1:** `CERTIFIED_FIRE_ALARM_ACTIVE_EVACUATE` (unconditional hardware bypass)
     - **P2:** `NETRA_CONFIRMED_FIRE_HUMAN_VERIFY`
     - **P3:** `NETRA_SMOKE_OR_THERMAL_ALERT_INSPECT`
     - **P4:** `PURVA_PRE_IGNITION_RISK_ADVISORY_INSPECT` (`confirmed_fire = False`)
     - **P5:** `DEGRADED_OR_OOD_CHECK_HARDWARE`
     - **P6:** `NOMINAL_MONITORING_ADVISORY`
   - Enforces `actuation_permitted = False` across all directives and writes persistent audit logs to `agni_map/logs/audit_log.jsonl`.

## 2. Unified API & Dashboard

- **FastAPI (`api/main.py` + `agni_map/api_routes.py`):**
  - `GET /api/v1/agni-map/status`
  - `GET /api/v1/agni-map/models`
  - `POST /api/v1/agni-map/correlate`
  - `GET /api/v1/agni-map/history`
  - `GET /api/v1/agni-map/audit-logs`
  - `POST /api/v1/agni-map/simulate-scenario`
- **React + Vite + Tailwind v4 Dashboard (`dashboard/`):** Built to `dashboard/dist/` and served at `/`, displaying separate AGNI-PURVA and AGNI-NETRA panels, AGNI-FUSION correlation/OOD status, AGNI-GUARD hardware alarm banner, historical event timeline, model versions, and audit logs.
