# AGNI MAP — Migration Report

## 1. Migration Summary
- **Source Root:** `/home/kundhan/Documents/data_FirePrediction` (original files preserved intact and unmodified)
- **Target Root:** `/home/kundhan/Documents/data_FirePrediction/AGNI_MAP`
- **Total Files Scanned & Copied:** `164,267`
- **SHA256 Verified:** `164,267 / 164,267` (`100%` checksum match)
- **Dataset Files Indexed:** `141,765` (see `FILE_MIGRATION_MANIFEST.csv` & `DATASET_INVENTORY.csv`)
- **Model Weight Files Indexed:** `28` (see `MODEL_INVENTORY.csv`)
- **Unclassified Files (`migration_review/`):** `0`

## 2. Ownership Mapping
- `raw/`, `processed/`, `labels/`, `validation/`, `datasets/`, `models/pipeline_*`, `inference/`, `safety_controller/`, `scripts/`, `analysis/`, `reports/01–23` -> **`AGNI_PURVA/`**
- `camera/*`, `reports/24–30` -> **`AGNI_NETRA/`**
- `api/`, `agni_map/`, `dashboard/`, `tests/` -> **`backend/`**, **`shared/`**, **`frontend/`**, **`tests/`**
- `reports/31–33`, `README.md` -> **`documentation/`**

## 3. Import & Path Updates
- Updated `5` Python files in `AGNI_PURVA/src/` and `18` Python files in `AGNI_NETRA/src/` via `deployment/scripts/02_rewrite_migrated_imports.py` so all model weights and internal schemas resolve inside `AGNI_MAP/`.
- Replaced cross-import in `AGNI_NETRA/src/inference/multimodal_fusion.py` (`from inference.schema` -> `from shared.schemas.events`).

## 4. Known Unresolved / Legacy Notes
- Legacy exploratory scripts in `AGNI_PURVA/scripts/` and `AGNI_NETRA/scripts/` retain historical reference paths to the original root; all production/inference modules (`src/inference/`) and backend services (`backend/`) use `AGNI_MAP/` paths exclusively.
