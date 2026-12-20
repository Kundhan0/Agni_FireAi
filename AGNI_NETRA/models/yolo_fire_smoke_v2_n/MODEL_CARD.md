# Model Card: yolo_fire_smoke_v2_n
- **Subsystem:** AGNI-NETRA (Fire & Smoke Detection)
- **Architecture:** yolo11n.pt (Ultralytics COCO pretrained)
- **Dataset:** Complete D-Fire (`21,527` images) + `CAM09` welding hard negatives
- **Val Metrics:** mAP50=`0.7246`, mAP50-95=`0.4162`
- **Test Metrics:** mAP50=`0.7198`, mAP50-95=`0.4027`, P=`0.7161`, R=`0.6619`
- **Per-Class AP50:** `{"fire": 0.6657, "smoke": 0.7739}`
- **Limitations:** Detects visible fire/smoke only (NOT pre-ignition). Requires site calibration.
