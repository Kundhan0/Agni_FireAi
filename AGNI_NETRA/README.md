# AGNI-NETRA — Visual & Thermal Fire Detection AI

## Scope & Responsibilities
AGNI-NETRA handles all camera, video, and thermal datasets (`CAM01`–`CAM15`) and models:
- Fire & smoke detection (`yolo_fire_smoke`, `yolo_fire_only`, `yolo_smoke_only`)
- PPE detection (`yolo_ppe`)
- Industrial object detection (`yolo_industrial_objects`)
- Colorized thermal hotspot classification (`thermal_anomaly_resnet18`)
- Post-ignition temporal video analysis (`temporal_video_gru`)

## Model Readiness Classifications
- **Fire / Smoke YOLO:** `NEEDS MORE DATA` (cross-camera recall on unseen CAM01 is 0.50; 69.43 FP/hr on CAM01 negatives)
- **PPE YOLO:** `NEEDS MORE DATA`
- **Industrial Object YOLO:** `EXPERIMENTAL PROTOTYPE`
- **Thermal ResNet18:** `EXPERIMENTAL PROTOTYPE` (colorized FLIR C5 JPEGs only; **not** calibrated radiometric °C regression)
- **Temporal GRU:** `OFFLINE RESEARCH ONLY` (post-ignition sequence modeling; not pre-ignition prediction)
