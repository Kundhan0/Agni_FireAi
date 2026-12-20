# STAGE 2 — REORGANIZATION PLAN (`AGNI_MAP`)

**Status:** Proposed Plan — Awaiting User Approval before Stage 3 execution.

---

## 1. Proposed Repository Structure (`AGNI_MAP/`)

```text
AGNI_MAP/
├── README.md
├── PROJECT_AUDIT.md
├── PROJECT_REORGANIZATION_REPORT.md      # (Created in Stage 7)
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore                            # Updated to exclude datasets, node_modules, caches, >50MB manifests
├── shared/
│   ├── config/settings.py                # Env-based paths (AGNI_MAP_ROOT, AGNI_MODE, AGNI_MAX_SYNC_DELTA_S)
│   ├── schemas/events.py
│   ├── logging/logger.py
│   └── utils/time_utils.py
├── AGNI_PURVA/
│   ├── README.md
│   ├── requirements.txt
│   ├── src/inference/                    # Updated to use AGNI_MAP_ROOT / relative paths (no /home/kundhan)
│   ├── models/pipeline_{A,B,C,D}*/       # Preserved untouched
│   ├── data/                             # EXCLUDED from Git (retained locally)
│   └── reports/
├── AGNI_NETRA/
│   ├── README.md
│   ├── requirements.txt
│   ├── config/                           # camera_streams.yaml, fire_detection.yaml, smoke_detection.yaml, thermal.yaml
│   ├── src/inference/                    # Updated to use AGNI_MAP_ROOT / relative paths (no /home/kundhan)
│   ├── models/                           # Preserved untouched (weights < 50MB each)
│   ├── data/                             # EXCLUDED from Git (retained locally, 19GB)
│   └── reports/
├── backend/
│   ├── main.py
│   ├── routes/{purva,netra,system}_routes.py
│   ├── services/{purva,netra}_service.py
│   ├── controllers/system_controller.py
│   └── Dockerfile                        # Added for containerized deployment
├── frontend/
│   ├── .env.example                      # VITE_API_BASE_URL=http://localhost:8010
│   ├── package.json
│   ├── vite.config.js
│   └── src/App.jsx                       # Updated to use VITE_API_BASE_URL
├── docs/
│   ├── ARCHITECTURE.md
│   ├── BACKEND_API.md
│   ├── FRONTEND.md
│   ├── MODEL_INFORMATION.md
│   ├── DEPLOYMENT.md
│   ├── INTEGRATION_GUIDE.md
│   └── VALIDATION_REPORT.md              # (Populated in Stage 4)
└── tests/
    └── system/test_restructured_agni_map.py
```

---

## 2. File Classification: Retain, Move, Exclude, Delete

| Category | Action | Details |
|---|---|---|
| **Runtime Backend & Inference** | **Retain & Clean** | `backend/`, `shared/`, `AGNI_PURVA/src/inference/`, `AGNI_NETRA/src/inference/` — replace hardcoded `/home/kundhan/...` paths with `AGNI_MAP_ROOT` / `Path(__file__).resolve()`. |
| **Frontend Testing UI** | **Retain & Configure** | `frontend/` — add `VITE_API_BASE_URL` support in `App.jsx` and `frontend/.env.example`. |
| **Production Model Weights** | **Preserve Untouched** | `AGNI_PURVA/models/*` and `AGNI_NETRA/models/*/weights/best.pt`, `thermal_anomaly_resnet18/best_model.pt`, `temporal_video_gru/best_gru.pt`. |
| **Datasets (`19.8 GB`)** | **Retain Locally / Exclude from Git** | `AGNI_NETRA/data/`, `AGNI_PURVA/data/`, `AGNI_NETRA/datasets/`, `AGNI_PURVA/datasets/` added to `.gitignore`. |
| **Large Manifests & Caches** | **Exclude from Git** | `documentation/FILE_MIGRATION_MANIFEST.csv` (`~90 MB`), `__pycache__/`, `frontend/node_modules/`, `frontend/dist/`, `shared/logging/logs/*.jsonl`. |
| **Deletions** | **None without approval** | No original datasets, weights, or scripts will be deleted. |
