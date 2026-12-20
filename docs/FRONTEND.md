# AGNI MAP — Standalone Testing Frontend

- **Stack:** React 19 + Vite 8 + Tailwind CSS v4 (`AGNI_MAP/frontend/`).
- **Configuration:** Copy `frontend/.env.example` to `frontend/.env` and set `VITE_API_BASE_URL=http://localhost:8010`.
- **Capabilities:** Video/image upload with YOLO bounding-box overlay, live webcam & ESP32-CAM URL polling, AGNI-PURVA vs AGNI-NETRA separated panels, scenario simulator, historical event timeline, model registry, and audit logs.
- **Run:** `cd frontend && npm install && npm run dev` (or `npm run build` for static serving by FastAPI at `/`).
