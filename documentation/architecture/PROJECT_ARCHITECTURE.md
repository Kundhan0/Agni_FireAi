# AGNI MAP — Project Architecture

## 1. Two-System Decoupled Architecture

- **`AGNI_PURVA/` (Fire Prediction & Sensor AI):** Owns sensor datasets (`DS01`–`DS20`), preprocessing, feature engineering, `pipeline_A_anomaly`–`pipeline_D_preignition`, sensor risk assessment, and sensor reports/visualisations.
- **`AGNI_NETRA/` (Visual & Thermal Fire Detection AI):** Owns camera/video/thermal datasets (`CAM01`–`CAM15`), YOLO fire/smoke/PPE/object models, `thermal_anomaly_resnet18`, `temporal_video_gru`, event tracking, and camera health monitoring.
- **`shared/`:** Common config (`settings.py`), logging (`logger.py`), unified event/audit schemas (`events.py`), and timestamp utilities (`time_utils.py`). Neither `AGNI_PURVA` nor `AGNI_NETRA` imports the other's internal models.
- **`backend/`:** Independent services (`purva_service.py`, `netra_service.py`), system correlation/safety controller (`system_controller.py`), and FastAPI routers (`/api/v1/purva/*`, `/api/v1/netra/*`, `/api/v1/system/*`).
- **`frontend/`:** React + Vite + Tailwind v4 operator dashboard (`AGNI-PURVA` prediction panel separated from `AGNI-NETRA` detection panel, `AGNI-GUARD` hardware alarm banner, historical timeline, model registry, audit logs).

## 2. Independent Startup Modes

`backend/main.py` supports `AGNI_MODE`:
- `AGNI_MODE=purva`: Boots only `/api/v1/purva/*` without loading AGNI-NETRA.
- `AGNI_MODE=netra`: Boots only `/api/v1/netra/*` without loading AGNI-PURVA.
- `AGNI_MODE=all` (default): Boots PURVA, NETRA, System correlation/safety routes, and the compiled frontend.
