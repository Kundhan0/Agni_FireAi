# AGNI MAP Deployment & Readiness Report

## 1. Independent & End-to-End Test Verification

1. **AGNI-NETRA Independent Suite (`camera/tests/test_agni_netra.py`):** `5/5` tests passed.
2. **AGNI-PURVA Independent Suite (`scripts/15_test_api_and_safety_controller.py`):** All 9 checks passed (HTTP 200/503, OOD abstention, certified alarm bypass).
3. **AGNI MAP Unified E2E Suite (`tests/test_agni_map_e2e.py`):** Verifies unified correlation, strict separation of predicted risk from confirmed fire, missing camera/sensor handling, OOD/degraded states, certified hardware alarm priority, audit logging, historical timeline, model version tracking, and compiled dashboard serving.
4. **Frontend Build (`dashboard/`):** `npm run build` (Vite + Tailwind v4) succeeded with zero errors.

## 2. Advisory & Non-Production Disclaimer

- AGNI MAP is **strictly advisory** (`advisory_only = True`, `actuation_permitted = False`).
- Existing certified physical fire detection and alarm systems remain 100% independent and retain unconditional Priority 1 bypass.
- Predicted pre-ignition or equipment risk from AGNI-PURVA is **never** presented as confirmed fire.
- **Not Certified for Production:** Site-specific industrial calibration, radiometric thermal cameras, real paired multi-sensor/camera pre-ignition recordings, and independent third-party safety validation are required before any controlled pilot deployment.
