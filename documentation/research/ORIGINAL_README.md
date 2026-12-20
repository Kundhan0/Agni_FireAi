# Suraksha Industrial Fire Prediction AI — Curated Dataset Collection

Comprehensive, verified, quality-checked, and standardized multi-modal dataset collection for the **Suraksha Fire Prediction AI** module.

- **Datasets Collected & Verified:** 20 open-access datasets (`2,206,120` standardized records) + 1 gated reference (`DS21` SUTD iTrust SWaT/WaDi/EPIC, documented as Access Request Required).
- **Coverage:** Categories A (Normal Industrial), B (Fire Sensor & Pre-Ignition), C (Smoke & Gas Leakage), D (Nuisance Rejection), E (Electrical, Motor & Bearing Faults), F (Thermal & Fire Calorimetry).

## Directory Layout
- `raw/` — Unmodified original downloaded files (`csv/`, `excel/`, `other_formats/`) + `download_manifest.json` (with SHA256 checksums).
- `datasets/` — Standardized Parquet datasets organized into the 10 functional category folders + `READMEs/` for every dataset.
- `labels/` — Class-indexed Parquet slices (`normal/`, `anomaly/`, `fire/`, `nuisance/`, `equipment_fault/`, `uncertain/`) + `labels_summary.json`.
- `processed/` — `cleaned/` (Section 6 Common Data Format), `normalized/` (train-fitted z-score), `resampled/` (5s uniform time-series), `feature_engineered/` (deltas & rolling stats), and `train_test_splits/` (experiment-disjoint splits).
- `validation/` — Independent facility/chamber validation (`DS03`, `DS04`) and test datasets (`DS02`, `DS06`).
- `analysis/` — JSON & CSV schema audits, quality metrics, and timestamp consistency checks.
- `visualisations/` — 16 analytical PNG figures covering time-series, fire vs nuisance, HRR, faults, class imbalance, and sensor coverage.
- `reports/` — 5 detailed engineering reports (Quality, Labels, ML Model Suitability, Split Documentation, Future Collection Gaps).
- `scripts/` — Reproducible Python pipeline (`01_download_datasets.py` through `05_generate_catalogue_and_docs.py`).
- `dataset_catalogue.xlsx` — Complete Excel catalogue with all 20 required fields, Model Suitability Matrix, and Category Summary.
