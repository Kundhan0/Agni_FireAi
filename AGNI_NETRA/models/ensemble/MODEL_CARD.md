# Model Card: AGNI-NETRA Detection Ensemble
- **Components:** `yolo_fire_smoke_v2` (YOLO11s) + `yolo_fire_only` (YOLO11s) + `yolo_smoke_only` (YOLO11s)
- **Fusion:** IoU-based multi-detector agreement + validation-tuned thresholds.
- **Limitations:** Requires independent site validation before industrial pilot use.
