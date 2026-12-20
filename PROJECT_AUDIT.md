# PROJECT AUDIT — AGNI MAP (`/home/kundhan/Documents/data_FirePrediction`)

**Audit Date:** 2026-12-20  
**Stage:** STAGE 1 — INSPECTION (Read-only audit; no files modified)

---

## 1. Project Identity & Purpose

- **Project Name:** **AGNI MAP** — Unified Multimodal Fire Intelligence Platform
- **Primary Classification:** A **complete multi-service AI application** containing:
  1. **AGNI-PURVA** — Sensor-based Fire Prediction & Pre-Ignition Risk AI (`DS01`–`DS20` tabular/time-series datasets, Isolation Forest, XGBoost, Random Forest, research pre-ignition pipeline).
  2. **AGNI-NETRA** — Camera/Video/Thermal Fire, Smoke, PPE, and Industrial Object Detection AI (`CAM01`–`CAM15` datasets, YOLO11s/YOLO11n, ResNet18 thermal classifier, PyTorch GRU temporal video classifier).
  3. **FastAPI Backend (`AGNI_MAP/backend/`)** — Independent + combined REST APIs (`/api/v1/purva/*`, `/api/v1/netra/*`, `/api/v1/system/*`) with `AGNI-FUSION` correlation and `AGNI-GUARD` deterministic safety controller.
  4. **Standalone Testing Frontend (`AGNI_MAP/frontend/`)** — React 19 + Vite 8 + Tailwind CSS v4 dashboard with scenario simulator, video/image upload + YOLO bounding-box overlay, live webcam/ESP32-CAM polling, historical event timeline, model registry, and audit logs.

---

## 2. Current Directory & Size Inventory

### Root (`/home/kundhan/Documents/data_FirePrediction/`)
- Contains the original pre-restructuring workspace (`raw/`, `processed/`, `datasets/`, `labels/`, `models/`, `inference/`, `safety_controller/`, `api/`, `agni_map/`, `camera/`, `dashboard/`, `reports/`, `scripts/`, `tests/`, `.venv/`).
- **`AGNI_MAP/`** (~20 GB total) is the restructured workspace:
  - `AGNI_NETRA/`: `19G` (includes `data/raw/` + `data/processed/` + `models/` + `src/`)
  - `AGNI_PURVA/`: `820M` (includes `data/` + `datasets/` + `models/` + `src/` + `reports/`)
  - `frontend/`: `155M` (includes `node_modules/` and `dist/`)
  - `documentation/`: `90M` (includes `FILE_MIGRATION_MANIFEST.csv`, `DATASET_INVENTORY.csv`, `MODEL_INVENTORY.csv`)
  - `shared/`: `6.2M`
  - `backend/`: `232K`
  - `deployment/`: `32K`
  - `tests/`: `32K`

### Git Status
- Neither `/home/kundhan/Documents/data_FirePrediction` nor `AGNI_MAP/` is currently initialized as a Git repository (`fatal: not a git repository`). No remotes or commit history exist yet.

---

## 3. Existing AI Models & Preserved Weights

### AGNI-PURVA (`AGNI_MAP/AGNI_PURVA/models/`)
- `pipeline_A_anomaly/model.joblib` (DS14 Isolation Forest — *Experimental Prototype Only*)
- `pipeline_B_chemical_fire/model.joblib` (DS05 XGBoost — *Research Training*)
- `pipeline_C_electrical_fault/model.joblib` (DS15 Random Forest — *Experimental Prototype Only*)
- `pipeline_D_preignition/model.joblib` (DS01 Pre-Ignition Research — *More Data Required*)

### AGNI-NETRA (`AGNI_MAP/AGNI_NETRA/models/`)
- `yolo_fire_smoke/weights/best.pt` & `yolo_fire_smoke_v2/weights/best.pt` (YOLO11n/s — *Needs More Data*)
- `yolo_fire_only/weights/best.pt` (YOLO11s, fine-tuned with CAM01 hard negatives)
- `yolo_smoke_only/weights/best.pt` (YOLO11s, fine-tuned with CAM01 hard negatives + HSV augmentation)
- `yolo_ppe/weights/best.pt` (YOLO11n — *Needs More Data*)
- `yolo_industrial_objects/weights/best.pt` (YOLO11n — *Experimental Prototype*)
- `thermal_anomaly_resnet18/best_model.pt` (`~43 MB`, ResNet18 — *Experimental Prototype, uncalibrated colorized JPEGs*)
- `temporal_video_gru/best_gru.pt` (PyTorch GRU — *Offline Research Only*)

All production model weights are under `50 MB` each (suitable for GitHub or Git LFS).

---

## 4. Backend, Frontend & Configuration Findings

1. **Backend (`AGNI_MAP/backend/`):**
   - `main.py` supports `AGNI_MODE=all|purva|netra`.
   - `routes/purva_routes.py` (`/api/v1/purva/*`), `routes/netra_routes.py` (`/api/v1/netra/*`), `routes/system_routes.py` (`/api/v1/system/*`).
   - `controllers/system_controller.py` implements `AGNI-FUSION` + `AGNI-GUARD` (`advisory_only=True`, `actuation_permitted=False`).
   - **Gap:** No `Dockerfile` yet; several `AGNI_PURVA/src/inference/*.py` and `AGNI_NETRA/src/inference/*.py` files still contain hardcoded `/home/kundhan/Documents/data_FirePrediction/AGNI_MAP/...` paths instead of environment-based `AGNI_MAP_ROOT` / relative paths.
2. **Frontend (`AGNI_MAP/frontend/`):**
   - React 19 + Vite 8 + Tailwind CSS v4.
   - Supports video/image upload with YOLO bounding-box overlay, live webcam/ESP32-CAM polling, scenario simulation, historical timeline, model registry, and audit logs.
   - **Gap:** `App.jsx` uses relative `/api/...` paths (works when served by FastAPI or Vite proxy) rather than `import.meta.env.VITE_API_BASE_URL` for standalone deployment; `vite.config.js` has `http://127.0.0.1:8010` as proxy target.
3. **Datasets & GitHub Readiness:**
   - `AGNI_NETRA/data/` (`~19 GB`) and `AGNI_PURVA/data/` (`~800 MB`) are inside `AGNI_MAP/` and **must be excluded from Git** (`.gitignore` does not yet exclude `AGNI_NETRA/data/`, `AGNI_PURVA/data/`, `frontend/node_modules/`, or `*.log`).
   - `documentation/FILE_MIGRATION_MANIFEST.csv` (`~90 MB`) should also be checked against GitHub's `100 MB` file limit.

---

## 5. Next Stage

Proceed to **STAGE 2 — REORGANIZATION PLAN** upon user approval.
