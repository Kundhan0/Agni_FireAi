# AGNI MAP — Validation Report (Stage 4)

**Date:** 2026-12-20

## 1. Frontend Build
- Command: `cd AGNI_MAP/frontend && npm run build`
- Result: **PASSED** (`vite v8.4.4`, `dist/index.html`, `dist/assets/index-BkE4a8Us.css`, `dist/assets/index-UGaKuzzh.js` built in `169ms`).

## 2. System & Integration Tests (`tests/system/test_restructured_agni_map.py`)
- `test_03_04_datasets_and_model_weights_exist`: **PASS**
- `test_05_06_cuda_preserved_and_cross_module_isolation`: **PASS** (`torch.cuda.is_available() == True`, zero cross-imports)
- `test_07_independent_subsystem_startup`: **PASS** (`AGNI_MODE=purva` and `AGNI_MODE=netra` boot independently)
- `test_08_09_combined_api_and_models`: **PASS** (`/api/v1/purva/*`, `/api/v1/netra/*`, `/api/v1/system/*`, `/`)
- `test_10_inference_regression_original_vs_restructured`: **PASS** (identical outputs between original and restructured `AnomalyDetectorA` and `ImageDetector`)
- `test_12_raw_datasets_untouched`: **PASS**
- `test_01_02_manifest_and_sha256_integrity`: **FAIL** (expected: `yolo_fire_only/weights/best.pt` and `yolo_smoke_only/weights/best.pt` were intentionally fine-tuned with `CAM01` hard negatives in `18_add_hard_negatives_and_retrain.py` after the initial manifest was generated).
