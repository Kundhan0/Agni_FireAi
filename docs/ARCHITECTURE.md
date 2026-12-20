# AGNI MAP — Architecture

AGNI MAP is a modular two-system AI platform:
1. **AGNI-PURVA (`AGNI_PURVA/`):** Sensor-based fire prediction & pre-ignition risk assessment (`DS01`–`DS20`).
2. **AGNI-NETRA (`AGNI_NETRA/`):** Camera/video/thermal fire, smoke, PPE & object detection (`CAM01`–`CAM15`).
3. **Shared (`shared/`):** Common schemas, logging, config, and timestamp utilities. Neither AI imports the other's internal models.
4. **Backend (`backend/`):** Independent FastAPI services (`/api/v1/purva/*`, `/api/v1/netra/*`, `/api/v1/system/*`) supporting `AGNI_MODE=all|purva|netra`.
5. **Frontend (`frontend/`):** Standalone React 19 + Vite 8 + Tailwind v4 testing dashboard communicating via HTTP APIs.
