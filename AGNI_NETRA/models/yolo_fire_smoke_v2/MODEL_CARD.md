# Model Card: yolo_fire_smoke_v2
- **Subsystem:** AGNI-NETRA (Fire & Smoke Detection)
- **Architecture:** yolo11s.pt (Ultralytics COCO pretrained)
- **Dataset:** Complete D-Fire (`21,527` images) + `CAM09` welding hard negatives
- **Val Metrics:** mAP50=`0.7337`, mAP50-95=`0.4191`
- **Test Metrics:** mAP50=`0.7277`, mAP50-95=`0.409`, P=`0.729`, R=`0.6622`
- **Per-Class AP50:** `{"fire": 0.6777, "smoke": 0.7777}`
- **Limitations:** Detects visible fire/smoke only (NOT pre-ignition). Requires site calibration.
