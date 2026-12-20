# AGNI MAP — Backend API

All endpoints are **advisory only** (`advisory_only: true`, `actuation_permitted: false`).

- **AGNI-PURVA (`/api/v1/purva/*`):** `GET /health`, `GET /models`, `POST /ingest`, `POST /predict/fire-risk`, `POST /predict/anomaly`, `POST /predict/electrical-fault`, `GET /history`
- **AGNI-NETRA (`/api/v1/netra/*`):** `GET /health`, `GET /models`, `POST /frame`, `POST /detect/fire-smoke`, `POST /detect/thermal`, `POST /detect/ppe`, `POST /detect/objects`, `POST /video/analyze`, `GET /events`
- **System (`/api/v1/system/*`):** `GET /health`, `GET /models`, `POST /aggregate`, `POST /capture-camera-url`, `GET /events`, `GET /audit-logs`, `POST /simulate-scenario`
