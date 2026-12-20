# Model Card: yolo_fire_only
- **Subsystem:** AGNI-NETRA (Fire & Smoke Detection)
- **Architecture:** yolo11s.pt (Ultralytics COCO pretrained)
- **Dataset:** Complete D-Fire (`21,527` images) + `CAM09` welding hard negatives
- **Val Metrics:** mAP50=`0.622`, mAP50-95=`0.3214`
- **Test Metrics:** mAP50=`0.6247`, mAP50-95=`0.3206`, P=`0.6306`, R=`0.5795`
- **Per-Class AP50:** `{"fire": 0.6247}`
- **Limitations:** Detects visible fire/smoke only (NOT pre-ignition). Requires site calibration.
