# AGNI MAP — API Documentation

All endpoints are **advisory only** (`advisory_only = true`, `actuation_permitted = false`).

## 1. AGNI-PURVA (`/api/v1/purva/*`)
- `GET /api/v1/purva/health` — Sensor subsystem health & loaded pipelines
- `GET /api/v1/purva/models` — Model versions and readiness classifications
- `POST /api/v1/purva/ingest` — Ingest sensor payload and run specified pipeline
- `POST /api/v1/purva/predict/fire-risk` — Chemical fire vs nuisance risk (DS05 XGBoost)
- `POST /api/v1/purva/predict/anomaly` — Industrial anomaly detection (DS14 Isolation Forest)
- `POST /api/v1/purva/predict/electrical-fault` — Electrical fault classification (DS15 Random Forest)
- `GET /api/v1/purva/history` — Recent sensor prediction events

## 2. AGNI-NETRA (`/api/v1/netra/*`)
- `GET /api/v1/netra/health` (alias `/status`) — Camera subsystem health & supported states
- `GET /api/v1/netra/models` — Camera/thermal/temporal model versions & readiness
- `POST /api/v1/netra/frame` (alias `/camera/frame`) — Base64/missing frame ingestion + health check
- `POST /api/v1/netra/detect/fire-smoke` (alias `/image/detect`) — Multipart image fire & smoke detection
- `POST /api/v1/netra/detect/thermal` — Colorized thermal hotspot classification
- `POST /api/v1/netra/detect/ppe` — PPE detection
- `POST /api/v1/netra/detect/objects` — Industrial object detection
- `POST /api/v1/netra/video/analyze` — Motion-aware video analysis with `EventTracker`
- `GET /api/v1/netra/events` — Recent camera detection events

## 3. System & AGNI-FUSION / AGNI-GUARD (`/api/v1/system/*` & `/api/v1/agni-map/*`)
- `GET /api/v1/system/health` — Unified platform health
- `GET /api/v1/system/models` — Full model registry across all subsystems
- `POST /api/v1/system/aggregate` — Timestamp/location correlation + AGNI-GUARD directive
- `GET /api/v1/system/events` — Historical correlated event timeline
- `GET /api/v1/system/audit-logs` — AGNI-GUARD safety controller audit log
- `POST /api/v1/system/simulate-scenario` — Deterministic verification scenarios
