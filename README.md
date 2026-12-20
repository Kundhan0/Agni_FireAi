# AGNI MAP — Unified Multimodal Fire Intelligence

AGNI MAP is structured into two independent AI subsystems connected through a shared schema, backend API, and deterministic safety controller:

1. **AGNI-PURVA (`AGNI_PURVA/`):** Fire Prediction & Pre-Ignition Risk Assessment (sensor time-series, anomaly detection, chemical fire classification, electrical fault classification).
2. **AGNI-NETRA (`AGNI_NETRA/`):** Fire, Smoke, PPE, Industrial Object & Thermal Anomaly Detection (RGB CCTV, video event tracking, colorized thermal classification).
3. **Shared & Backend (`shared/`, `backend/`, `frontend/`):** Decoupled schemas, logging, `/api/v1/purva/*`, `/api/v1/netra/*`, `/api/v1/system/*`, and React+Tailwind dashboard.

> **Advisory Notice:** AGNI MAP is an advisory research/experimental prototype (`actuation_permitted = False`). Certified physical fire alarm systems remain independent with Priority 1 bypass.
