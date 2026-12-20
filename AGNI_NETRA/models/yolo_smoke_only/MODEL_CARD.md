# Model Card: yolo_smoke_only
- **Subsystem:** AGNI-NETRA (Fire & Smoke Detection)
- **Architecture:** yolo11s.pt (Ultralytics COCO pretrained)
- **Dataset:** Complete D-Fire (`21,527` images) + `CAM09` welding hard negatives
- **Val Metrics:** mAP50=`0.7663`, mAP50-95=`0.4659`
- **Test Metrics:** mAP50=`0.7562`, mAP50-95=`0.4439`, P=`0.7861`, R=`0.6763`
- **Per-Class AP50:** `{"smoke": 0.7562}`
- **Limitations:** Detects visible fire/smoke only (NOT pre-ignition). Requires site calibration.
