# AGNI-NETRA Evaluation & Readiness Report

**Subsystem:** AGNI-NETRA (Multimodal Fire, Smoke & Thermal Anomaly Detection — AGNI MAP)  
**Scope:** Existing fire, smoke, and observable thermal anomaly detection only. Does **not** claim pre-ignition prediction (reserved for AGNI-PURVA) and does **not** directly actuate fire suppression or shutdown equipment.

---

## 1. Dataset Expansion & Leakage Controls

- **Full D-Fire Corpus (`CAM03`):** All 12 Parquet shards downloaded (`21,527` total images: `14,764` train, `2,457` val, `4,306` test; `14,692` fire boxes, `11,865` smoke boxes, `9,838` negative images).
- **Hard Negatives (`CAM09`):** `26` welding spark images integrated across train/val/test with zero fire/smoke boxes so sparks are not labeled as fire.
- **Split Integrity:** Train/val/test splits preserve shard/source boundaries; validation thresholds are selected strictly on `val` (`optimized_val_thresholds.json`), never on `test`.

---

## 2. YOLO Size Comparison & Dedicated Detectors (Held-Out Test Split)

| Model | Base Weights | Val mAP50 | Test mAP50 | Test mAP50-95 | Test Box Prec | Test Box Recall | Fire AP50 | Smoke AP50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `yolo_fire_smoke_v2_n` | `yolo11n.pt` | 0.7246 | 0.7198 | 0.4027 | 0.7161 | 0.6619 | 0.6657 | 0.7739 |
| `yolo_fire_smoke_v2` | `yolo11s.pt` | 0.7337 | 0.7277 | 0.4090 | 0.7290 | 0.6622 | 0.6777 | 0.7777 |
| `yolo_fire_only` | `yolo11s.pt` | 0.6220 | 0.6247 | 0.3206 | 0.6306 | 0.5795 | 0.6247 | — |
| `yolo_smoke_only` | `yolo11s.pt` | 0.7663 | 0.7562 | 0.4439 | 0.7861 | 0.6763 | — | 0.7562 |

### Image-Level Test Evaluation (Validation-Selected Thresholds)

| Model | Val Thr | Test Samples | Test Pos / Neg | Image Prec | Image Recall | Image F1 | Image PR-AUC | Image FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo_fire_smoke_v2` | 0.20 | 1,000 | 496 / 504 | 0.9722 | 0.9153 | 0.9429 | 0.9845 | 0.0258 |
| `yolo_fire_only` | 0.15 | 1,000 | 257 / 743 | 0.9528 | 0.9416 | 0.9472 | 0.9708 | 0.0162 |
| `yolo_smoke_only` | 0.15 | 1,000 | 442 / 558 | 0.8884 | 0.9186 | 0.9032 | 0.9523 | 0.0914 |

---

## 3. False Alarm & Event-Level Video Evaluation

- **CAM09 Welding Sparks (6 test images):** `0` false fire detections, `0` false smoke detections (`false_positive_rate = 0.0`).
- **CAM01 Negative Videos (8 clips, `259.24s` total):**
  - Raw frame-level false detections: `26` frames (`361.06 / hour`).
  - With `EventTracker` (`persistence_frames=2`): `5` confirmed false events (`69.43 / hour`).
- **CAM01 Positive Videos (8 clips):**
  - Event-level recall: `4 / 8` (`0.50`), `4` missed events, mean detection delay `1.61s`.

---

## 4. Cross-Camera Generalization (Unseen Video Sources)

| Source | Videos Evaluated | Videos w/ Fire Detection | Videos w/ Smoke Detection | Notes |
|---|---:|---:|---:|---|
| `CAM01_firesense_pos` | 4 | 2 | 2 | Domain gap on small/distant outdoor flames |
| `CAM13_nist_battery` | 3 | 1 | 0 | `1740073860.mp4` detected (7 fire frames, 2 events) |
| `CAM14_nist_combustion` | 3 | 0 | 0 | Low-intensity/short transient combustion missed |
| `CAM15_li_ion_propagation` | 2 | 0 | 0 | 1-hr thermal-RGB overlay videos; first 20 frames @ 0.5fps precede runaway |

---

## 5. Robustness & Safety State Verification

- **Safety States Enforced:** `NORMAL`, `FIRE_DETECTED`, `SMOKE_DETECTED`, `CRITICAL_DEGRADED`, `UNKNOWN`.
- **Degraded/Disconnected Handling:** Disconnected (`None`), blank/black frames, and frozen streams (`>=2` identical frames) all return `CRITICAL_DEGRADED` and are never reported as `NORMAL` or safe. Low-light (`0.25x` brightness) triggers `health.status = DEGRADED`.
- **API & Tests:** `camera/tests/test_agni_netra.py` (`5/5` tests passing) verifies `CameraHealthMonitor`, `EventTracker`, `CameraManager`, `/api/v1/health`, and all 7 `/api/v1/netra/*` FastAPI routes.
- **Demo Video:** Rendered to `camera/visualisations/agni_netra_demo.mp4` (`120` annotated frames across `CAM01_FIRESENSE` and `CAM13_NIST_BATTERY`).

---

## 6. Limitations & Next Requirements Before Pilot

1. **Not Production Ready:** Event recall on unseen `CAM01` (`0.50`) and `69.43` false events/hr on `CAM01` negatives require site-specific industrial CCTV fine-tuning and higher temporal persistence / motion gating before pilot deployment.
2. **Nuisance Coverage:** Only welding sparks (`CAM09`, 26 images) are explicitly represented as hard negatives; labeled steam, dust, and furnace-glare industrial clips are still required.
3. **Thermal Modality:** `CAM04` consists of colorized FLIR C5 JPEGs without radiometric calibration; `thermal_resnet` classifies visual thermal patterns only and does not measure calibrated `°C`.
