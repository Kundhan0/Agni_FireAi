# Model Card: yolo_fire_smoke
- **Architecture:** YOLO11n
- **Data YAML:** `/home/kundhan/Documents/data_FirePrediction/camera/training_data/yolo_fire_smoke/data.yaml`
- **Test Metrics:** mAP50=`0.1006`, mAP50-95=`0.0441`, Precision=`0.1979`, Recall=`0.2191`
- **Per-Class AP50:** `{"fire": 0.0855, "smoke": 0.1157}`
- **Limitations:** Trained on open benchmark shards; requires site-specific camera calibration and nuisance validation before pilot deployment.
