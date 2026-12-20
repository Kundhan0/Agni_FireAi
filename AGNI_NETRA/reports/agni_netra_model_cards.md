# AGNI-NETRA Model Cards

## 1. `yolo_fire_smoke_v2` (YOLO11s Fire + Smoke)
- **Task:** Bounding-box detection of `fire` and `smoke` in RGB frames.
- **Training Data:** Full D-Fire (`14,764` train, `2,457` val, `4,306` test) + `CAM09` welding spark hard negatives.
- **Metrics:** Test `mAP50 = 0.7277` (`fire: 0.6777`, `smoke: 0.7777`), Image F1 `0.9429` at val-selected threshold `0.20`.
- **Limitations:** Trained primarily on D-Fire; cross-camera recall drops on unseen laboratory setups (`CAM01`, `CAM14`). Advisory only.

## 2. `yolo_fire_only` (YOLO11s Fire-Only)
- **Task:** Dedicated `fire` bounding-box detection.
- **Metrics:** Test `mAP50 = 0.6247`, Image F1 `0.9472` at val threshold `0.15`, FPR `0.0162`.
- **Limitations:** Does not detect smoke; paired with `yolo_smoke_only` inside `ImageDetector`.

## 3. `yolo_smoke_only` (YOLO11s Smoke-Only)
- **Task:** Dedicated `smoke` bounding-box detection.
- **Metrics:** Test `mAP50 = 0.7562`, Image F1 `0.9032` at val threshold `0.15`, FPR `0.0914`.
- **Limitations:** Higher false positive rate (`9.14%`) on steam/haze/clouds; requires `EventTracker` persistence.

## 4. `thermal_resnet` (ResNet18 Thermal Hotspot Classifier)
- **Task:** Binary hotspot anomaly classification on colorized thermal imagery (`CAM04` FLIR C5 motors).
- **Limitations:** Colorized JPEG inputs only; **not** radiometrically calibrated temperature measurement. Experimental research only.

## 5. `temporal_video` (PyTorch GRU Temporal Classifier)
- **Task:** Post-ignition fire/smoke sequence classification across consecutive video frames.
- **Limitations:** Trained on post-ignition/observable sequences; must **not** be used to claim pre-ignition prediction. Experimental research only.

## 6. `agni_netra_detection_ensemble`
- **Task:** Late-fusion configuration (`camera/models/ensemble/ensemble_config.json`) combining `yolo_fire_smoke_v2`, `yolo_fire_only`, and `yolo_smoke_only` with `EventTracker` persistence and `CameraHealthMonitor`.
- **Safety Policy:** Advisory only. `CRITICAL_DEGRADED` on camera disconnect, blank frame, or frozen stream. Never actuates suppression.
